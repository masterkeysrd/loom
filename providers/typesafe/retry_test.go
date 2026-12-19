package loomtypesafe

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func newRetryRequest(ctx context.Context, url string) func() (*http.Request, error) {
	return func() (*http.Request, error) {
		return http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	}
}

func TestRetryableStatus(t *testing.T) {
	for code, want := range map[int]bool{
		200: false, 400: false, 401: false, 404: false, 422: false,
		408: true, 429: true, 500: true, 502: true, 503: true, 529: true, 599: true,
	} {
		if got := retryableStatus(code); got != want {
			t.Errorf("retryableStatus(%d) = %v, want %v", code, got, want)
		}
	}
}

func TestBackoffDelayBounds(t *testing.T) {
	for attempt, max := range []time.Duration{500 * time.Millisecond, time.Second, 2 * time.Second, 4 * time.Second, 5 * time.Second, 5 * time.Second} {
		min := time.Duration(float64(max) * 0.75)
		for range 50 {
			if d := backoffDelay(attempt); d < min || d > max {
				t.Fatalf("backoffDelay(%d) = %v, want within [%v, %v]", attempt, d, min, max)
			}
		}
	}
}

func TestServerRetryDelay(t *testing.T) {
	now := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	tests := []struct {
		name    string
		headers map[string]string
		want    time.Duration
		ok      bool
	}{
		{"none", nil, 0, false},
		{"seconds", map[string]string{"Retry-After": "3"}, 3 * time.Second, true},
		{"fractional seconds", map[string]string{"Retry-After": "1.5"}, 1500 * time.Millisecond, true},
		{"milliseconds", map[string]string{"Retry-After-Ms": "250"}, 250 * time.Millisecond, true},
		{"ms wins over seconds", map[string]string{"Retry-After-Ms": "250", "Retry-After": "9"}, 250 * time.Millisecond, true},
		{"invalid ms falls back to seconds", map[string]string{"Retry-After-Ms": "x", "Retry-After": "2"}, 2 * time.Second, true},
		{"http date", map[string]string{"Retry-After": now.Add(4 * time.Second).UTC().Format(http.TimeFormat)}, 4 * time.Second, true},
		{"past date", map[string]string{"Retry-After": now.Add(-time.Minute).UTC().Format(http.TimeFormat)}, 0, false},
		{"too long", map[string]string{"Retry-After": "61"}, 0, false},
		{"exactly max", map[string]string{"Retry-After": "60"}, 60 * time.Second, true},
		{"negative", map[string]string{"Retry-After": "-1"}, 0, false},
		{"garbage", map[string]string{"Retry-After": "soon"}, 0, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			h := http.Header{}
			for k, v := range tt.headers {
				h.Set(k, v)
			}
			got, ok := serverRetryDelay(h, now)
			if ok != tt.ok || got != tt.want {
				t.Fatalf("serverRetryDelay = %v, %v; want %v, %v", got, ok, tt.want, tt.ok)
			}
		})
	}
}

func TestDoWithRetryStatuses(t *testing.T) {
	tests := []struct {
		name         string
		status       int
		maxRetries   int
		wantRequests int32
		wantStatus   int
	}{
		{"500 is retried", 500, 2, 3, 500},
		{"503 is retried", 503, 2, 3, 503},
		{"408 is retried", 408, 1, 2, 408},
		{"429 is retried", 429, 2, 3, 429},
		{"400 is not retried", 400, 2, 1, 400},
		{"401 is not retried", 401, 2, 1, 401},
		{"zero retries", 500, 0, 1, 500},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				w.Header().Set("Retry-After-Ms", "0")
				w.WriteHeader(tt.status)
			}))
			defer srv.Close()

			p := &Provider{httpClient: srv.Client(), maxRetries: tt.maxRetries}
			resp, err := p.doWithRetry(context.Background(), newRetryRequest(context.Background(), srv.URL))
			if err != nil {
				t.Fatal(err)
			}
			_ = resp.Body.Close()
			if resp.StatusCode != tt.wantStatus || calls.Load() != tt.wantRequests {
				t.Fatalf("status=%d calls=%d, want status=%d calls=%d", resp.StatusCode, calls.Load(), tt.wantStatus, tt.wantRequests)
			}
		})
	}
}

func TestDoWithRetrySucceedsAfterFailure(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if calls.Add(1) == 1 {
			w.Header().Set("Retry-After-Ms", "0")
			w.WriteHeader(http.StatusBadGateway)
			return
		}
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	p := &Provider{httpClient: srv.Client(), maxRetries: 2}
	resp, err := p.doWithRetry(context.Background(), newRetryRequest(context.Background(), srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK || calls.Load() != 2 {
		t.Fatalf("status=%d calls=%d", resp.StatusCode, calls.Load())
	}
}

type flakyTransport struct {
	failures int32
	calls    atomic.Int32
	next     http.RoundTripper
}

func (f *flakyTransport) RoundTrip(r *http.Request) (*http.Response, error) {
	if f.calls.Add(1) <= f.failures {
		return nil, errors.New("connection reset")
	}
	return f.next.RoundTrip(r)
}

func TestDoWithRetryRetriesConnectionErrors(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	defer srv.Close()

	ft := &flakyTransport{failures: 1, next: http.DefaultTransport}
	p := &Provider{httpClient: &http.Client{Transport: ft}, maxRetries: 2}
	resp, err := p.doWithRetry(context.Background(), newRetryRequest(context.Background(), srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if ft.calls.Load() != 2 {
		t.Fatalf("calls = %d, want 2", ft.calls.Load())
	}

	ft = &flakyTransport{failures: 10, next: http.DefaultTransport}
	p = &Provider{httpClient: &http.Client{Transport: ft}, maxRetries: 1}
	if _, err := p.doWithRetry(context.Background(), newRetryRequest(context.Background(), srv.URL)); err == nil {
		t.Fatal("expected the connection error once retries run out")
	}
	if ft.calls.Load() != 2 {
		t.Fatalf("calls = %d, want 2", ft.calls.Load())
	}
}

func TestDoWithRetryStopsWhenBudgetWouldBeExceeded(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		calls.Add(1)
		w.Header().Set("Retry-After", "45")
		w.WriteHeader(http.StatusTooManyRequests)
	}))
	defer srv.Close()

	p := &Provider{httpClient: srv.Client(), maxRetries: 2}
	start := time.Now()
	resp, err := p.doWithRetry(context.Background(), newRetryRequest(context.Background(), srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests || calls.Load() != 1 || time.Since(start) > 5*time.Second {
		t.Fatalf("status=%d calls=%d elapsed=%v", resp.StatusCode, calls.Load(), time.Since(start))
	}
}

func TestDoWithRetryHonorsContextCancellation(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Retry-After", "20")
		w.WriteHeader(http.StatusServiceUnavailable)
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(50*time.Millisecond, cancel)

	p := &Provider{httpClient: srv.Client(), maxRetries: 2}
	start := time.Now()
	_, err := p.doWithRetry(ctx, newRetryRequest(ctx, srv.URL))
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err = %v, want context.Canceled", err)
	}
	if time.Since(start) > 5*time.Second {
		t.Fatal("cancellation did not interrupt the wait")
	}
}

func TestDoWithRetryPropagatesRequestBuildError(t *testing.T) {
	p := &Provider{httpClient: http.DefaultClient, maxRetries: 2}
	want := errors.New("build failed")
	if _, err := p.doWithRetry(context.Background(), func() (*http.Request, error) { return nil, want }); !errors.Is(err, want) {
		t.Fatalf("err = %v", err)
	}
}
