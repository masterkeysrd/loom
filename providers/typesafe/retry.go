package loomtypesafe

import (
	"context"
	"io"
	"math/rand/v2"
	"net/http"
	"strconv"
	"strings"
	"time"
)

const (
	retryBackoffInitial = 500 * time.Millisecond
	retryBackoffMax     = 5 * time.Second
	retryBackoffJitter  = 0.25
	retryAfterMax       = 60 * time.Second
	retryBudget         = 30 * time.Second
)

func retryableStatus(code int) bool {
	return code == http.StatusRequestTimeout || code == http.StatusTooManyRequests || (code >= 500 && code <= 599)
}

func backoffDelay(attempt int) time.Duration {
	d := retryBackoffInitial
	for i := 0; i < attempt && d < retryBackoffMax; i++ {
		d *= 2
	}
	d = min(d, retryBackoffMax)
	return time.Duration(float64(d) * (1 - retryBackoffJitter*rand.Float64()))
}

func serverRetryDelay(h http.Header, now time.Time) (time.Duration, bool) {
	if v := strings.TrimSpace(h.Get("Retry-After-Ms")); v != "" {
		if ms, err := strconv.ParseFloat(v, 64); err == nil && ms >= 0 {
			return validRetryAfter(time.Duration(ms * float64(time.Millisecond)))
		}
	}
	v := strings.TrimSpace(h.Get("Retry-After"))
	if v == "" {
		return 0, false
	}
	if sec, err := strconv.ParseFloat(v, 64); err == nil && sec >= 0 {
		return validRetryAfter(time.Duration(sec * float64(time.Second)))
	}
	if t, err := http.ParseTime(v); err == nil {
		return validRetryAfter(t.Sub(now))
	}
	return 0, false
}

func validRetryAfter(d time.Duration) (time.Duration, bool) {
	if d < 0 || d > retryAfterMax {
		return 0, false
	}
	return d, true
}

func retryDelay(resp *http.Response, attempt int) time.Duration {
	if resp != nil {
		if d, ok := serverRetryDelay(resp.Header, time.Now()); ok {
			return d
		}
	}
	return backoffDelay(attempt)
}

func sleepContext(ctx context.Context, d time.Duration) error {
	if d <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// doWithRetry sends the request built by newRequest, retrying connection
// failures and the statuses 408, 429 and 5xx with the same policy as the
// TypeSafe SDKs: exponential backoff from 500 ms to 5 s with 25% jitter, the
// server Retry-After and retry-after-ms headers honored up to 60 s, and a 30 s
// total retry budget. When retries run out the last response is returned for
// the caller to report.
func (p *Provider) doWithRetry(ctx context.Context, newRequest func() (*http.Request, error)) (*http.Response, error) {
	start := time.Now()
	for attempt := 0; ; attempt++ {
		req, err := newRequest()
		if err != nil {
			return nil, err
		}
		resp, err := p.httpClient.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}
			if attempt >= p.maxRetries {
				return nil, err
			}
			delay := backoffDelay(attempt)
			if time.Since(start)+delay >= retryBudget {
				return nil, err
			}
			if sleepErr := sleepContext(ctx, delay); sleepErr != nil {
				return nil, sleepErr
			}
			continue
		}

		if !retryableStatus(resp.StatusCode) || attempt >= p.maxRetries {
			return resp, nil
		}
		delay := retryDelay(resp, attempt)
		if time.Since(start)+delay >= retryBudget {
			return resp, nil
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if err := sleepContext(ctx, delay); err != nil {
			return nil, err
		}
	}
}
