package media_test

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"net"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/vbcherepanov/silica/gateway/internal/media"
)

func newStore(t *testing.T, limit int64) *media.Store {
	t.Helper()
	s, err := media.NewStore(filepath.Join(t.TempDir(), "media"), limit, nil)
	if err != nil {
		t.Fatal(err)
	}
	return s
}

func TestStoreCreatesPrivateDirectoriesAndRandomFiles(t *testing.T) {
	s := newStore(t, 0)
	if st, err := os.Stat(s.Root()); err != nil || st.Mode().Perm() != 0o700 {
		t.Fatalf("root: %v %v", st, err)
	}
	d, err := s.NewDir()
	if err != nil {
		t.Fatal(err)
	}
	if st, err := os.Stat(d.Path()); err != nil || st.Mode().Perm() != 0o700 || filepath.Dir(d.Path()) != s.Root() {
		t.Fatalf("instance dir: %v %v", st, err)
	}
	names := map[string]bool{}
	for range 5 {
		f, err := d.Put([]byte("x"), "png")
		if err != nil {
			t.Fatal(err)
		}
		st, err := os.Stat(f.Path)
		if err != nil || st.Mode().Perm() != 0o600 || filepath.Dir(f.Path) != d.Path() || !strings.HasSuffix(f.Path, ".png") {
			t.Fatalf("%v %v", st, err)
		}
		if names[f.Path] {
			t.Fatal("name reused")
		}
		names[f.Path] = true
	}
	d2, _ := s.NewDir()
	if d.Path() == d2.Path() {
		t.Fatal("instances share a directory")
	}
}

func TestPutRejectsClientControlledExtensions(t *testing.T) {
	d, _ := newStore(t, 0).NewDir()
	for _, ext := range []string{"", "../x", "a/b", "png;rm", "PNG", "toolongext", ".png"} {
		if _, err := d.Put([]byte("x"), ext); !errors.Is(err, media.ErrBadExt) {
			t.Errorf("ext %q: %v", ext, err)
		}
	}
	entries, _ := os.ReadDir(d.Path())
	if len(entries) != 0 {
		t.Fatalf("rejected writes left files: %v", entries)
	}
}

func TestTotalSizeCapAndRelease(t *testing.T) {
	d, _ := newStore(t, 10).NewDir()
	a, err := d.Put(make([]byte, 6), "wav")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Put(make([]byte, 6), "wav"); !errors.Is(err, media.ErrFull) {
		t.Fatalf("over the cap: %v", err)
	}
	if entries, _ := os.ReadDir(d.Path()); len(entries) != 1 {
		t.Fatalf("a refused write left a file: %v", entries)
	}
	a.Remove()
	a.Remove()
	if d.Used() != 0 {
		t.Fatalf("used = %d", d.Used())
	}
	if _, err := d.Put(make([]byte, 10), "wav"); err != nil {
		t.Fatalf("space was not given back: %v", err)
	}
}

func TestCloseRemovesEverythingAndBlocksWrites(t *testing.T) {
	d, _ := newStore(t, 0).NewDir()
	if _, err := d.Put([]byte("x"), "wav"); err != nil {
		t.Fatal(err)
	}
	if err := d.Close(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(d.Path()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("directory survived: %v", err)
	}
	if _, err := d.Put([]byte("x"), "wav"); !errors.Is(err, media.ErrClosed) {
		t.Fatalf("%v", err)
	}
}

func TestNewStoreSweepsOnlyInstanceDirectories(t *testing.T) {
	root := filepath.Join(t.TempDir(), "media")
	s, err := media.NewStore(root, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	d, _ := s.NewDir()
	if _, err := d.Put([]byte("x"), "wav"); err != nil {
		t.Fatal(err)
	}
	stranger := filepath.Join(root, "keep-me")
	if err := os.Mkdir(stranger, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := media.NewStore(root, 0, nil); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(d.Path()); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("a leftover instance directory survived the sweep: %v", err)
	}
	if _, err := os.Stat(stranger); err != nil {
		t.Fatalf("the sweep removed something that is not ours: %v", err)
	}
}

func TestNewStoreTightensAWideRoot(t *testing.T) {
	root := filepath.Join(t.TempDir(), "media")
	if err := os.Mkdir(root, 0o755); err != nil {
		t.Fatal(err)
	}
	s, err := media.NewStore(root, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if st, _ := os.Stat(s.Root()); st.Mode().Perm() != 0o700 {
		t.Fatalf("mode %v", st.Mode())
	}
}

func TestOpenAndDiscardRefuseEverythingButARegularFileInsideTheDirectory(t *testing.T) {
	s := newStore(t, 0)
	d, _ := s.NewDir()
	other, _ := s.NewDir()
	inside, _ := d.Put([]byte("audio"), "pcm")
	foreign, _ := other.Put([]byte("secret"), "pcm")
	outside := filepath.Join(t.TempDir(), "outside.txt")
	if err := os.WriteFile(outside, []byte("nope"), 0o600); err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(d.Path(), "link.pcm")
	if err := os.Symlink(outside, link); err != nil {
		t.Fatal(err)
	}
	dirLink := filepath.Join(t.TempDir(), "dirlink")
	if err := os.Symlink(d.Path(), dirLink); err != nil {
		t.Fatal(err)
	}
	sub := filepath.Join(d.Path(), "sub")
	if err := os.Mkdir(sub, 0o700); err != nil {
		t.Fatal(err)
	}
	bad := []string{
		"", "relative.pcm", outside, foreign.Path, link, sub, d.Path(),
		filepath.Join(d.Path(), "..", filepath.Base(other.Path()), filepath.Base(foreign.Path)),
		filepath.Join(d.Path(), "missing.pcm"), "/etc/passwd", d.Path() + "/",
	}
	for _, p := range bad {
		if f, err := d.Open(p); err == nil {
			_ = f.Close()
			t.Errorf("Open(%q) succeeded", p)
		}
	}
	if err := d.Discard(outside); err == nil {
		t.Error("Discard removed a path outside the directory")
	}
	if _, err := os.Stat(outside); err != nil {
		t.Fatalf("outside file was removed: %v", err)
	}
	if _, err := os.Stat(foreign.Path); err != nil {
		t.Fatalf("another instance's file was removed: %v", err)
	}
	f, err := d.Open(inside.Path)
	if err != nil {
		t.Fatalf("a valid file: %v", err)
	}
	_ = f.Close()
	if err := d.Discard(inside.Path); err != nil {
		t.Fatal(err)
	}
	if err := d.Discard(inside.Path); err != nil {
		t.Fatalf("discarding a gone file: %v", err)
	}
}

func encodePNG(t *testing.T, w, h int) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewGray(image.Rect(0, 0, w, h))); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

func webpHeader(chunk string, payload []byte) []byte {
	body := append([]byte("WEBP"+chunk), 0, 0, 0, 0)
	body = append(body, payload...)
	out := append([]byte("RIFF"), 0, 0, 0, 0)
	return append(out, body...)
}

func TestSniffImage(t *testing.T) {
	var jpg bytes.Buffer
	if err := jpeg.Encode(&jpg, image.NewRGBA(image.Rect(0, 0, 7, 5)), nil); err != nil {
		t.Fatal(err)
	}
	var g bytes.Buffer
	pal := image.NewPaletted(image.Rect(0, 0, 4, 3), color.Palette{color.Black, color.White})
	if err := gif.Encode(&g, pal, nil); err != nil {
		t.Fatal(err)
	}
	bmp := make([]byte, 54)
	copy(bmp, "BM")
	binary.LittleEndian.PutUint32(bmp[14:], 40)
	binary.LittleEndian.PutUint32(bmp[18:], 9)
	binary.LittleEndian.PutUint32(bmp[22:], uint32(0xFFFFFFFA)) // -6: a top-down bitmap
	lossy := make([]byte, 20)
	copy(lossy[3:], []byte{0x9d, 0x01, 0x2a})
	binary.LittleEndian.PutUint16(lossy[6:], 33)
	binary.LittleEndian.PutUint16(lossy[8:], 21)
	lossless := []byte{0x2f, 0x0a, 0x00, 0x00, 0x00, 0, 0, 0, 0, 0}
	ext := make([]byte, 20)
	ext[4], ext[7] = 99, 49 // canvas 100 x 50
	cases := []struct {
		name   string
		data   []byte
		format string
		w, h   int
	}{
		{"png", encodePNG(t, 12, 8), media.FormatPNG, 12, 8},
		{"jpeg", jpg.Bytes(), media.FormatJPEG, 7, 5},
		{"gif", g.Bytes(), media.FormatGIF, 4, 3},
		{"bmp", bmp, media.FormatBMP, 9, 6},
		{"webp lossy", webpHeader("VP8 ", lossy), media.FormatWebP, 33, 21},
		{"webp lossless", webpHeader("VP8L", lossless), media.FormatWebP, 11, 1},
		{"webp extended", webpHeader("VP8X", ext), media.FormatWebP, 100, 50},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			img, err := media.SniffImage(c.data)
			if err != nil || img.Format != c.format || img.Width != c.w || img.Height != c.h {
				t.Fatalf("%+v %v", img, err)
			}
			if img.Pixels() != int64(c.w*c.h) {
				t.Fatalf("pixels %d", img.Pixels())
			}
		})
	}
	if img, _ := media.SniffImage(jpg.Bytes()); img.Ext() != "jpg" {
		t.Fatalf("jpeg ext %q", img.Ext())
	}
}

func TestSniffImageRejectsWhatItCannotTrust(t *testing.T) {
	big := encodePNG(t, 2, 2)
	binary.BigEndian.PutUint32(big[16:], 1<<31-1) // IHDR width of a decompression bomb
	zero := encodePNG(t, 2, 2)
	binary.BigEndian.PutUint32(zero[16:], 0)
	for name, data := range map[string][]byte{
		"empty": nil, "text": []byte("hello, I am not an image"), "svg": []byte("<svg xmlns='http://www.w3.org/2000/svg'/>"),
		"html": []byte("<html><script>alert(1)</script>"), "pdf": []byte("%PDF-1.7"), "elf": []byte("\x7fELF\x02\x01\x01"),
		"png signature only": []byte("\x89PNG\r\n\x1a\n"), "truncated jpeg": []byte("\xff\xd8\xff\xe0\x00\x10JFIF"),
		"short bmp": []byte("BM\x00\x00"), "short webp": []byte("RIFF\x00\x00\x00\x00WEBPVP8 "), "gif header only": []byte("GIF89a"),
	} {
		if _, err := media.SniffImage(data); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
	if _, err := media.SniffImage([]byte("hello, I am not an image")); !errors.Is(err, media.ErrUnknownFormat) {
		t.Errorf("text: %v", err)
	}
	if _, err := media.SniffImage(zero); !errors.Is(err, media.ErrCorrupt) {
		t.Errorf("zero width: %v", err)
	}
	if img, err := media.SniffImage(big); err == nil && img.Pixels() < 1<<30 {
		t.Errorf("a bomb header reads as %+v", img)
	}
}

func TestFormatAllowedTreatsAliasesAsOneFormat(t *testing.T) {
	cases := []struct {
		format  string
		allowed []string
		want    bool
	}{
		{media.FormatJPEG, []string{"jpg"}, true}, {media.FormatJPEG, []string{"JPEG"}, true}, {media.FormatPNG, []string{"jpeg"}, false},
		{media.AudioM4A, []string{"mp4"}, true}, {media.AudioOGG, []string{"opus"}, true}, {media.AudioWAV, []string{"flac"}, false},
		{media.AudioWAV, nil, false},
	}
	for _, c := range cases {
		if got := media.FormatAllowed(c.format, c.allowed); got != c.want {
			t.Errorf("%s in %v = %v", c.format, c.allowed, got)
		}
	}
}

func TestSniffAudio(t *testing.T) {
	cases := map[string]struct {
		data []byte
		want string
	}{
		"wav":       {[]byte("RIFF\x24\x00\x00\x00WAVEfmt "), media.AudioWAV},
		"flac":      {[]byte("fLaC\x00\x00\x00\x22"), media.AudioFLAC},
		"ogg":       {[]byte("OggS\x00\x02"), media.AudioOGG},
		"mp3 tag":   {[]byte("ID3\x04\x00\x00"), media.AudioMP3},
		"mp3 frame": {[]byte{0xff, 0xfb, 0x90, 0x00}, media.AudioMP3},
		"aac":       {[]byte{0xff, 0xf1, 0x50, 0x80}, media.AudioAAC},
		"m4a":       {[]byte("\x00\x00\x00\x20ftypM4A "), media.AudioM4A},
		"webm":      {[]byte{0x1a, 0x45, 0xdf, 0xa3, 0x01}, media.AudioWebM},
	}
	for name, c := range cases {
		if got, err := media.SniffAudio(c.data); err != nil || got != c.want {
			t.Errorf("%s: %q %v", name, got, err)
		}
	}
	for name, data := range map[string][]byte{"empty": nil, "text": []byte("RIFX not a wav"), "riff avi": []byte("RIFF\x00\x00\x00\x00AVI LIST"), "png": []byte("\x89PNG\r\n\x1a\n"), "sync no layer": {0xff, 0xe1, 0, 0}} {
		if _, err := media.SniffAudio(data); !errors.Is(err, media.ErrUnknownAudio) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestPublicAddr(t *testing.T) {
	for _, a := range []string{
		"8.8.8.8", "1.1.1.1", "93.184.216.34", "2606:4700:4700::1111", "::ffff:8.8.8.8",
	} {
		if !media.PublicAddr(netip.MustParseAddr(a)) {
			t.Errorf("%s should be public", a)
		}
	}
	for _, a := range []string{
		"127.0.0.1", "127.9.9.9", "::1", "10.0.0.1", "172.16.5.4", "192.168.1.1", "169.254.169.254", "169.254.0.1", "fe80::1",
		"fd00::1", "fc00::1", "0.0.0.0", "::", "224.0.0.1", "ff02::1", "255.255.255.255", "100.64.0.1", "100.127.255.255",
		"192.0.0.1", "192.0.2.1", "198.18.0.1", "198.51.100.1", "203.0.113.1", "240.0.0.1", "::ffff:127.0.0.1", "::ffff:10.0.0.1",
		"::ffff:169.254.169.254", "64:ff9b::7f00:1", "2002:7f00:1::1", "2001:db8::1", "2001::1",
	} {
		if media.PublicAddr(netip.MustParseAddr(a)) {
			t.Errorf("%s must not be public", a)
		}
	}
}

func allowAll(netip.Addr) bool { return true }

func TestFetcherBlocksPrivateTargetsAtConnectTime(t *testing.T) {
	var hit atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { hit.Store(true) }))
	defer srv.Close()
	f := media.NewFetcher(media.FetchOptions{})
	for _, url := range []string{srv.URL, "http://127.0.0.1:1/x", "http://[::1]:1/", "http://localhost:1/", "http://169.254.169.254/latest/meta-data/", "http://0x7f.1:80/", "http://2130706433/"} {
		if _, err := f.Fetch(context.Background(), url); err == nil {
			t.Errorf("%s was fetched", url)
		}
	}
	if hit.Load() {
		t.Fatal("the request reached a loopback server")
	}
	if _, err := f.Fetch(context.Background(), srv.URL); !errors.Is(err, media.ErrFetchBlocked) {
		t.Fatalf("%v", err)
	}
}

func TestFetcherRejectsOtherSchemesAndCredentials(t *testing.T) {
	f := media.NewFetcher(media.FetchOptions{Allow: allowAll})
	for _, url := range []string{"file:///etc/passwd", "ftp://example.com/a", "gopher://example.com", "data:image/png;base64,AAAA", "//example.com/a", "http://", "http://user:pw@example.com/a", "javascript:alert(1)", ""} {
		if _, err := f.Fetch(context.Background(), url); err == nil {
			t.Errorf("%q was accepted", url)
		}
	}
}

func TestFetcherDownloadsWithinLimits(t *testing.T) {
	payload := []byte(strings.Repeat("a", 100))
	var sawCredentials atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Cookie") != "" || r.Header.Get("Authorization") != "" {
			sawCredentials.Store(true)
		}
		switch r.URL.Path {
		case "/ok":
			_, _ = w.Write(payload)
		case "/chunked-big":
			for range 50 {
				_, _ = w.Write(payload)
				w.(http.Flusher).Flush()
			}
		case "/missing":
			http.NotFound(w, r)
		case "/slow":
			time.Sleep(2 * time.Second)
		case "/hop1":
			http.Redirect(w, r, "/hop2", http.StatusFound)
		case "/hop2":
			http.Redirect(w, r, "/hop3", http.StatusFound)
		case "/hop3":
			_, _ = w.Write(payload)
		}
	}))
	defer srv.Close()
	f := media.NewFetcher(media.FetchOptions{Allow: allowAll, MaxBytes: 1000, Timeout: 500 * time.Millisecond, MaxRedirects: 1})
	if data, err := f.Fetch(context.Background(), srv.URL+"/ok"); err != nil || !bytes.Equal(data, payload) {
		t.Fatalf("%d %v", len(data), err)
	}
	if _, err := f.Fetch(context.Background(), srv.URL+"/chunked-big"); !errors.Is(err, media.ErrFetchTooLarge) {
		t.Fatalf("an unbounded body: %v", err)
	}
	if _, err := f.Fetch(context.Background(), srv.URL+"/missing"); !errors.Is(err, media.ErrFetchFailed) {
		t.Fatalf("404: %v", err)
	}
	if _, err := f.Fetch(context.Background(), srv.URL+"/slow"); !errors.Is(err, media.ErrFetchFailed) {
		t.Fatalf("a slow server: %v", err)
	}
	if _, err := f.Fetch(context.Background(), srv.URL+"/hop1"); !errors.Is(err, media.ErrFetchFailed) {
		t.Fatalf("redirects beyond the cap: %v", err)
	}
	if sawCredentials.Load() {
		t.Fatal("credentials were sent")
	}
	none := media.NewFetcher(media.FetchOptions{Allow: allowAll, MaxRedirects: -1})
	if _, err := none.Fetch(context.Background(), srv.URL+"/hop3"); err != nil {
		t.Fatal(err)
	}
	if _, err := none.Fetch(context.Background(), srv.URL+"/hop1"); err == nil {
		t.Fatal("a redirect was followed with the limit at 0")
	}
}

func TestFetcherChecksEveryRedirectHop(t *testing.T) {
	var secretHit atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/start" {
			http.Redirect(w, r, "/secret", http.StatusFound)
			return
		}
		secretHit.Store(true)
		_, _ = w.Write([]byte("internal"))
	}))
	defer srv.Close()
	// The first connection is allowed (the public host); the redirect target resolves to a blocked address.
	var dials atomic.Int32
	f := media.NewFetcher(media.FetchOptions{MaxRedirects: 2, Allow: func(netip.Addr) bool { return dials.Add(1) == 1 }})
	if _, err := f.Fetch(context.Background(), srv.URL+"/start"); !errors.Is(err, media.ErrFetchBlocked) || secretHit.Load() {
		t.Fatalf("a redirect reached the blocked target: hit=%v err=%v", secretHit.Load(), err)
	}
}

func TestFetcherResolvesNamesBeforeDialling(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	f := media.NewFetcher(media.FetchOptions{Timeout: time.Second})
	// localhost resolves to a loopback address: the name must not get around the policy.
	if _, err := f.Fetch(context.Background(), "http://localhost:"+strings.Split(ln.Addr().String(), ":")[1]+"/"); !errors.Is(err, media.ErrFetchBlocked) {
		t.Fatalf("%v", err)
	}
}

func TestAudioSeconds(t *testing.T) {
	wav := func(dataLen int, declared uint32) []byte {
		b := []byte("RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data")
		b = append(b, byte(declared), byte(declared>>8), byte(declared>>16), byte(declared>>24))
		return append(b, make([]byte, dataLen)...)
	}
	if s, ok := media.AudioSeconds(wav(32000, 32000), media.AudioWAV); !ok || s != 1 {
		t.Fatalf("wav: %v %v", s, ok)
	}
	if s, ok := media.AudioSeconds(wav(16000, 0xFFFFFFFF), media.AudioWAV); !ok || s != 0.5 {
		t.Fatalf("a streamed wav takes what is there: %v %v", s, ok)
	}
	flac := append([]byte("fLaC\x00\x00\x00\x22\x10\x00\x10\x00\x00\x00\x00\x00\x00\x00"), 0x0a, 0xc4, 0x40, 0x00, 0x00, 0xac, 0x44)
	flac = append(flac, make([]byte, 20)...)
	if s, ok := media.AudioSeconds(flac, media.AudioFLAC); !ok || s < 0.99 || s > 1.01 {
		t.Fatalf("flac: %v %v (%x)", s, ok, flac[:30])
	}
	if _, ok := media.AudioSeconds([]byte("ID3"), media.AudioMP3); ok {
		t.Fatal("mp3 duration is unknown")
	}
	if _, ok := media.AudioSeconds([]byte("RIFF\x00\x00\x00\x00WAVE"), media.AudioWAV); ok {
		t.Fatal("a header without data has no duration")
	}
}

func TestSniffVideoNamesTheContainerByContent(t *testing.T) {
	for name, c := range map[string]struct {
		data []byte
		want string
	}{
		"mp4":  {append([]byte{0, 0, 0, 0x18}, []byte("ftypisom")...), media.VideoMP4},
		"webm": {[]byte{0x1a, 0x45, 0xdf, 0xa3, 0x01}, media.VideoWebM},
		"avi":  {[]byte("RIFF\x00\x00\x00\x00AVI LIST"), media.VideoAVI},
	} {
		if got, err := media.SniffVideo(c.data); err != nil || got != c.want {
			t.Errorf("%s: %q, %v", name, got, err)
		}
	}
	for name, data := range map[string][]byte{"empty": nil, "text": []byte("hello world, not video"), "wave": []byte("RIFF\x00\x00\x00\x00WAVEfmt ")} {
		if _, err := media.SniffVideo(data); !errors.Is(err, media.ErrUnknownVideo) {
			t.Errorf("%s: %v", name, err)
		}
	}
}
