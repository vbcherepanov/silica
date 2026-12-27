package engine_test

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/engine"
	"github.com/vbcherepanov/silica/gateway/internal/enginetest"
	"github.com/vbcherepanov/silica/gateway/internal/wire"
)

const testTimeout = 10 * time.Second

func launch(t *testing.T, f *enginetest.Fake, mod ...func(*engine.Options)) *engine.Instance {
	t.Helper()
	sup := enginetest.NewSupervisor(t, f, mod...)
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m", ModelPath: "/models/m"}, nil)
	if err != nil {
		t.Fatalf("launch: %v", err)
	}
	t.Cleanup(func() {
		if err := inst.Stop(); err != nil {
			t.Errorf("stop: %v", err)
		}
	})
	return inst
}

func gen(id string) wire.Generate {
	return wire.Generate{ID: id, Kind: wire.KindChat, Messages: json.RawMessage(`[{"role":"user","content":"hi"}]`)}
}

func collect(t *testing.T, s *engine.Stream) (string, wire.Delta) {
	t.Helper()
	var sb strings.Builder
	var last wire.Delta
	ctx, cancel := context.WithTimeout(context.Background(), testTimeout)
	defer cancel()
	for {
		d, err := s.Recv(ctx)
		if errors.Is(err, io.EOF) {
			return sb.String(), last
		}
		if err != nil {
			t.Fatalf("collecting stream: %v", err)
		}
		sb.WriteString(d.Text)
		last = d
	}
}

func TestLaunchReady(t *testing.T) {
	f := enginetest.New(nil)
	inst := launch(t, f)
	r := inst.Client.Ready()
	if r.Protocol != wire.ProtocolVersion || r.Model.MaxModelLen == 0 {
		t.Fatalf("unexpected ready: %+v", r)
	}
}

func TestDemultiplexInterleaved(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(g wire.Generate) enginetest.Script {
			sc := enginetest.TextScript(g.ID+"-a", g.ID+"-b", g.ID+"-c")
			for i := range sc.Steps {
				sc.Steps[i].Delay = time.Duration(1+i) * time.Millisecond
			}
			return sc
		}}
	})
	inst := launch(t, f)
	const n = 8
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			id := "seq" + string(rune('A'+i))
			s, err := inst.Client.Generate(context.Background(), gen(id))
			if err != nil {
				t.Errorf("generate %s: %v", id, err)
				return
			}
			text, last := collect(t, s)
			if want := id + "-a" + id + "-b" + id + "-c"; text != want {
				t.Errorf("%s: got %q want %q", id, text, want)
			}
			if last.Fin != wire.FinStop || last.Usage == nil || last.Usage.CompletionTokens != 3 {
				t.Errorf("%s: bad final delta %+v", id, last)
			}
			if err := s.Err(); err != nil {
				t.Errorf("%s: unexpected stream error %v", id, err)
			}
		}()
	}
	wg.Wait()
}

func TestRequestError(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			return enginetest.Script{Reject: &wire.ErrorEvent{Code: wire.CodeContextLengthExceeded, Status: 400, Message: "too long"}}
		}}
	})
	inst := launch(t, f)
	_, err := inst.Client.Generate(context.Background(), gen("x"))
	var re *engine.RequestError
	if !errors.As(err, &re) || re.Code != wire.CodeContextLengthExceeded || re.Status != 400 {
		t.Fatalf("got %v", err)
	}
}

func TestCancelViaStreamClose(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			sc := enginetest.TextScript("a")
			sc.Hang = true
			return sc
		}}
	})
	inst := launch(t, f)
	s, err := inst.Client.Generate(context.Background(), gen("h"))
	if err != nil {
		t.Fatal(err)
	}
	s.Close()
	s.Close() // idempotent
	waitFor(t, func() bool { return len(f.Last("m").Cancels()) == 1 })
	if got := f.Last("m").Cancels(); got[0] != "h" {
		t.Fatalf("cancels = %v", got)
	}
}

func TestExplicitCancelEndsWithCancelledDelta(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			sc := enginetest.TextScript("a")
			sc.Hang = true
			return sc
		}}
	})
	inst := launch(t, f)
	s, err := inst.Client.Generate(context.Background(), gen("h"))
	if err != nil {
		t.Fatal(err)
	}
	if err := inst.Client.Cancel("h"); err != nil {
		t.Fatal(err)
	}
	_, last := collect(t, s)
	if last.Fin != wire.FinCancelled || last.Usage == nil {
		t.Fatalf("final delta: %+v", last)
	}
}

func TestGenerateContextCancelled(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			return enginetest.Script{Hang: true}
		}}
	})
	inst := launch(t, f)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := inst.Client.Generate(ctx, gen("c")); err == nil {
		// accepted may win the race against a pre-cancelled context; both outcomes are valid
		t.Log("accepted before cancellation was observed")
	}
}

func TestSlowConsumerNeverBlocksReader(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(g wire.Generate) enginetest.Script {
			if g.ID == "slow" {
				chunks := make([]string, 200)
				for i := range chunks {
					chunks[i] = "x"
				}
				return enginetest.TextScript(chunks...)
			}
			return enginetest.TextScript("ok")
		}}
	})
	inst := launch(t, f, func(o *engine.Options) { o.StreamBuffer = 4 })
	slow, err := inst.Client.Generate(context.Background(), gen("slow"))
	if err != nil {
		t.Fatal(err)
	}
	// never read from slow; the other sequence must still complete
	fast, err := inst.Client.Generate(context.Background(), gen("fast"))
	if err != nil {
		t.Fatal(err)
	}
	text, _ := collect(t, fast)
	if text != "ok" {
		t.Fatalf("fast text %q", text)
	}
	waitFor(t, func() bool { return errors.Is(slow.Err(), engine.ErrSlowConsumer) })
	waitFor(t, func() bool { return len(f.Last("m").Cancels()) > 0 })
}

func TestStreamRecvHonoursContextAndTryRecv(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			return enginetest.Script{Steps: []enginetest.Step{{Text: "a", Tokens: 1}}, Hang: true}
		}}
	})
	inst := launch(t, f)
	s, err := inst.Client.Generate(context.Background(), gen("r"))
	if err != nil {
		t.Fatal(err)
	}
	first, err := s.Recv(context.Background())
	if err != nil || first.Text != "a" {
		t.Fatalf("first delta: %+v %v", first, err)
	}
	if _, ok := s.TryRecv(); ok {
		t.Fatal("TryRecv returned a delta although none is pending")
	}
	ctx, cancel := context.WithCancelCause(context.Background())
	cause := errors.New("client gone")
	cancel(cause)
	if _, err := s.Recv(ctx); !errors.Is(err, cause) {
		t.Fatalf("Recv on a done context: %v", err)
	}
	s.Close()
	if _, err := s.Recv(context.Background()); !errors.Is(err, io.EOF) {
		t.Fatalf("Recv after Close: %v", err)
	}
}

func TestCrashFailsAllInFlight(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			return enginetest.Script{Hang: true}
		}}
	})
	inst := launch(t, f)
	streams := make([]*engine.Stream, 3)
	for i := range streams {
		s, err := inst.Client.Generate(context.Background(), gen("s"+string(rune('0'+i))))
		if err != nil {
			t.Fatal(err)
		}
		streams[i] = s
	}
	f.Last("m").Crash()
	for _, s := range streams {
		collect(t, s)
		if !errors.Is(s.Err(), engine.ErrEngineCrashed) {
			t.Fatalf("stream err = %v", s.Err())
		}
	}
	select {
	case <-inst.Done():
	case <-time.After(testTimeout):
		t.Fatal("instance not done after crash")
	}
	if _, err := inst.Client.Generate(context.Background(), gen("after")); !errors.Is(err, engine.ErrEngineCrashed) {
		t.Fatalf("generate after crash: %v", err)
	}
	if _, err := inst.Client.Tokenize(context.Background(), wire.Tokenize{}); !errors.Is(err, engine.ErrEngineCrashed) {
		t.Fatalf("tokenize after crash: %v", err)
	}
}

func TestCrashMidStreamDeliversPartialThenError(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script {
			sc := enginetest.TextScript("a", "b", "c")
			sc.Crash, sc.CrashAfter = true, 2
			return sc
		}}
	})
	inst := launch(t, f)
	s, err := inst.Client.Generate(context.Background(), gen("m"))
	if err != nil {
		t.Fatal(err)
	}
	text, last := collect(t, s)
	if text != "ab" || last.Fin != "" || !errors.Is(s.Err(), engine.ErrEngineCrashed) {
		t.Fatalf("text=%q last=%+v err=%v", text, last, s.Err())
	}
}

func TestTokenizeDetokenize(t *testing.T) {
	inst := launch(t, enginetest.New(nil))
	text := "héy"
	res, err := inst.Client.Tokenize(context.Background(), wire.Tokenize{Text: &text})
	if err != nil || res.Count != 3 || res.MaxModelLen == 0 {
		t.Fatalf("tokenize: %+v %v", res, err)
	}
	back, err := inst.Client.Detokenize(context.Background(), res.Tokens)
	if err != nil || back.Text != text {
		t.Fatalf("detokenize: %+v %v", back, err)
	}
}

func TestStatsHandlerAndLastStats(t *testing.T) {
	f := enginetest.New(nil)
	sup := enginetest.NewSupervisor(t, f)
	got := make(chan engine.StatsUpdate, 4)
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m"}, func(u engine.StatsUpdate) { got <- u })
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := inst.Stop(); err != nil {
			t.Error(err)
		}
	})
	f.Last("m").SendStats(wire.Stats{Running: 7, PromptTokensTotal: 99})
	select {
	case u := <-got:
		if u.Stats.Running != 7 || u.Stats.PromptTokensTotal != 99 {
			t.Fatalf("stats: %+v", u.Stats)
		}
		raw, ok := inst.Client.LastStats()
		if !ok || !bytes.Equal(raw, u.Raw) || !strings.Contains(string(raw), `"running":7`) {
			t.Fatalf("last stats: %s", raw)
		}
	case <-time.After(testTimeout):
		t.Fatal("no stats")
	}
}

func TestLaunchFailures(t *testing.T) {
	tests := []struct {
		name string
		b    enginetest.Behavior
		mod  func(*engine.Options)
		want string
		is   error
	}{
		{"fatal", enginetest.Behavior{LoadFatal: "metal exploded"}, nil, "metal exploded", nil},
		{"exit before socket", enginetest.Behavior{NoSocket: true}, nil, "exited", nil},
		{"fatal reason has no user paths", enginetest.Behavior{LoadFatal: "MissingExtra: No module named 'cv2' (/Users/bob/venv/lib/python3.12/site-packages/x.py)"}, nil, "No module named 'cv2' (…/x.py)", nil},
		{"stderr only", enginetest.Behavior{NoSocket: true, ExitStderr: "Traceback (most recent call last):\n  File \"/Users/bob/venv/silica_engine/__main__.py\", line 3, in <module>\nModuleNotFoundError: No module named 'cv2'\n"}, nil, "ModuleNotFoundError: No module named 'cv2'", nil},
		{"load timeout", enginetest.Behavior{LoadDelay: 5 * time.Second}, func(o *engine.Options) { o.LoadTimeout = 150 * time.Millisecond }, "", engine.ErrLoadTimeout},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			f := enginetest.New(func(engine.Spec) enginetest.Behavior { return tc.b })
			var mods []func(*engine.Options)
			if tc.mod != nil {
				mods = append(mods, tc.mod)
			}
			sup := enginetest.NewSupervisor(t, f, mods...)
			_, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m"}, nil)
			if err == nil {
				t.Fatal("expected error")
			}
			if tc.want != "" && !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q lacks %q", err, tc.want)
			}
			if strings.Contains(err.Error(), "/Users/bob") || len(err.Error()) > 1024 {
				t.Fatalf("error carries a user path or is unbounded: %q", err)
			}
			if tc.is != nil && !errors.Is(err, tc.is) {
				t.Fatalf("error %v is not %v", err, tc.is)
			}
			select {
			case <-f.Last("m").Done():
			case <-time.After(testTimeout):
				t.Fatal("failed launch left the process running")
			}
		})
	}
}

func TestLaunchCancelledContext(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior { return enginetest.Behavior{LoadDelay: 5 * time.Second} })
	sup := enginetest.NewSupervisor(t, f)
	ctx, cancel := context.WithCancel(context.Background())
	go func() {
		time.Sleep(50 * time.Millisecond)
		cancel()
	}()
	if _, err := sup.Launch(ctx, engine.Spec{ModelID: "m"}, nil); !errors.Is(err, context.Canceled) {
		t.Fatalf("got %v", err)
	}
}

func TestStopGraceful(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior {
		return enginetest.Behavior{Script: func(wire.Generate) enginetest.Script { return enginetest.Script{Hang: true} }}
	})
	sup := enginetest.NewSupervisor(t, f)
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	s, err := inst.Client.Generate(context.Background(), gen("g"))
	if err != nil {
		t.Fatal(err)
	}
	if err := inst.Stop(); err != nil {
		t.Fatal(err)
	}
	_, last := collect(t, s)
	if last.Fin != wire.FinCancelled {
		t.Fatalf("shutdown must cancel running sequences, got %+v", last)
	}
	select {
	case <-inst.Exited():
	default:
		t.Fatal("process still running after Stop")
	}
}

func TestStopEscalatesToKill(t *testing.T) {
	f := enginetest.New(func(engine.Spec) enginetest.Behavior { return enginetest.Behavior{IgnoreShutdown: true} })
	sup := enginetest.NewSupervisor(t, f, func(o *engine.Options) {
		o.ShutdownGrace = 100 * time.Millisecond
		o.TermGrace = 100 * time.Millisecond
	})
	inst, err := sup.Launch(context.Background(), engine.Spec{ModelID: "m"}, nil)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	if err := inst.Stop(); err != nil {
		t.Fatal(err)
	}
	if time.Since(start) < 200*time.Millisecond {
		t.Fatal("Stop did not wait for the grace periods")
	}
	if err := f.Last("m").Err(); err == nil || err.Error() != "killed" {
		t.Fatalf("exit err = %v", err)
	}
}

func TestSpecArgs(t *testing.T) {
	s := engine.Spec{
		ModelPath: "/m", Socket: "/s", ParentPID: 42, MemoryLimitBytes: 100, KVBudgetBytes: 50, MaxNumSeqs: 8,
		MaxLanes: 2, CacheDir: "/c", CacheDiskBytes: 7, ChatTemplateKwargs: json.RawMessage(`{"a":1}`), LogLevel: "info",
	}
	got := strings.Join(s.Args(), " ")
	for _, want := range []string{
		"--model /m", "--socket /s", "--parent-pid 42", "--memory-limit-bytes 100", "--kv-budget-bytes 50",
		"--max-num-seqs 8", "--max-lanes 2", "--cache-dir /c", "--cache-disk-bytes 7",
		`--chat-template-kwargs {"a":1}`, "--log-level info",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("args %q lack %q", got, want)
		}
	}
	if strings.Contains(got, "--max-model-len") || strings.Contains(got, "--cache-ram-bytes") {
		t.Errorf("unset flags must be omitted: %q", got)
	}
	noDisk := strings.Join(engine.Spec{ModelPath: "/m", Socket: "/s"}.Args(), " ")
	if strings.Contains(noDisk, "--cache-dir") {
		t.Errorf("cache dir must be omitted when empty: %q", noDisk)
	}
}

func TestSpecArgsForModalities(t *testing.T) {
	s := engine.Spec{
		ModelPath: "/m", Socket: "/s", Kind: "asr", MediaDir: "/media/i-1",
		Modal: engine.ModalLimits{MaxBatch: 4, MaxImages: 2, MaxAudioSeconds: 60, MaxAudioBytes: 1000, MaxVideoBytes: 2000, MaxTTSChars: 500, SeparationWindowBytes: 2000},
	}
	got := strings.Join(s.Args(), " ")
	for _, want := range []string{"--kind asr", "--media-dir /media/i-1", "--max-batch 4", "--max-images 2", "--max-audio-seconds 60", "--max-audio-bytes 1000", "--max-video-bytes 2000", "--max-tts-chars 500", "--separation-window-bytes 2000"} {
		if !strings.Contains(got, want) {
			t.Errorf("args %q lack %q", got, want)
		}
	}
	plain := strings.Join(engine.Spec{ModelPath: "/m", Socket: "/s"}.Args(), " ")
	for _, flag := range []string{"--kind", "--media-dir", "--max-batch", "--max-image", "--max-audio", "--max-tts", "--separation"} {
		if strings.Contains(plain, flag) {
			t.Errorf("unset %s must be omitted: %q", flag, plain)
		}
	}
}

func TestRelayLine(t *testing.T) {
	var buf bytes.Buffer
	log := slog.New(slog.NewJSONHandler(&buf, &slog.HandlerOptions{Level: slog.LevelDebug}))
	engine.RelayLine(context.Background(), log, "qwen", []byte(`{"ts":"2026-01-01T00:00:00Z","level":"warning","event":"slow_step","ms":812}`))
	engine.RelayLine(context.Background(), log, "qwen", []byte(`Traceback: boom`))
	lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
	if len(lines) != 2 {
		t.Fatalf("lines: %q", lines)
	}
	var first map[string]any
	if err := json.Unmarshal([]byte(lines[0]), &first); err != nil {
		t.Fatal(err)
	}
	if first["level"] != "WARN" || first["msg"] != "slow_step" || first["model"] != "qwen" || first["ms"] != float64(812) {
		t.Fatalf("relayed: %v", first)
	}
	if !strings.Contains(lines[1], "Traceback: boom") || !strings.Contains(lines[1], `"model":"qwen"`) {
		t.Fatalf("plain line: %s", lines[1])
	}
}

func waitFor(t *testing.T, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(testTimeout)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatal("condition not met in time")
		}
		time.Sleep(2 * time.Millisecond)
	}
}

func TestSummarizeStderrKeepsTheCauseAndBoundsIt(t *testing.T) {
	raw := strings.Repeat("noise line\n", 400) +
		`{"ts":"t","level":"info","event":"loading"}` + "\n" +
		`{"ts":"t","level":"error","event":"load_failed","error":"MissingExtra: No module named 'cv2'"}` + "\n"
	got := engine.SummarizeStderr([]byte(raw))
	if !strings.Contains(got, "load_failed: MissingExtra: No module named 'cv2'") || len(got) > engine.MaxExitDetailBytes {
		t.Fatalf("summary %q (%d bytes)", got, len(got))
	}
	if got := engine.SummarizeStderr([]byte("\x1b[31mred\x00\n\n")); got != "red" {
		t.Fatalf("control characters survived: %q", got)
	}
	if got := engine.SummarizeStderr(nil); got != "" {
		t.Fatalf("empty stderr: %q", got)
	}
}
