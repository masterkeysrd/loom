package loomtypesafe_test

import (
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"testing"

	"github.com/masterkeysrd/loom/profile"
	loomtypesafe "github.com/masterkeysrd/loom/providers/typesafe"
)

func TestDocumentedModelsHaveProfiles(t *testing.T) {
	p, err := loomtypesafe.New("key")
	if err != nil {
		t.Fatal(err)
	}

	names := []string{
		loomtypesafe.ModelJevLatest,
		loomtypesafe.ModelJevPreview,
		loomtypesafe.ModelJev1_16_0,
		loomtypesafe.ModelJev1_14_0,
		loomtypesafe.ModelJev1_13_0,
	}
	for _, name := range names {
		t.Run(name, func(t *testing.T) {
			prof, ok := p.GetProfile(name)
			if !ok {
				t.Fatalf("missing profile for documented model %q", name)
			}
			if prof.ID != name {
				t.Errorf("ID = %q, want %q", prof.ID, name)
			}
			if !prof.Capabilities.Decision {
				t.Error("expected Decision capability")
			}
			if prof.Limits.Context != 64000 {
				t.Errorf("context = %d, want 64000", prof.Limits.Context)
			}
			if prof.Pricing.Input != 0.042 || prof.Pricing.Output != 0 {
				t.Errorf("pricing = %+v, want input 0.042 and free output", prof.Pricing)
			}
			wantInputs := []profile.Modality{profile.ModalityText, profile.ModalityImage}
			if !reflect.DeepEqual(prof.Modalities.Inputs, wantInputs) {
				t.Errorf("inputs = %v, want %v", prof.Modalities.Inputs, wantInputs)
			}
		})
	}

	preview, _ := p.GetProfile(loomtypesafe.ModelJevPreview)
	latest16, _ := p.GetProfile(loomtypesafe.ModelJev1_16_0)
	if preview.ReleaseDate != latest16.ReleaseDate {
		t.Errorf("jev-preview must mirror jev-1.16.0, got release %q vs %q", preview.ReleaseDate, latest16.ReleaseDate)
	}
}

func modelsServer(t *testing.T, body string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv
}

func TestMissingProfiles(t *testing.T) {
	srv := modelsServer(t, `{"models":[
		{"name":"jev-latest"},
		{"name":"jev-9.9.9"},
		{"name":"jev-1.16.0"},
		{"name":"jev-8.8.8"}
	]}`)

	p, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}

	missing, err := p.MissingProfiles(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"jev-8.8.8", "jev-9.9.9"}; !reflect.DeepEqual(missing, want) {
		t.Fatalf("missing = %v, want %v", missing, want)
	}

	p.OverrideProfile("jev-9.9.9", profile.Profile{ID: "jev-9.9.9"})
	missing, err = p.MissingProfiles(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"jev-8.8.8"}; !reflect.DeepEqual(missing, want) {
		t.Fatalf("missing after override = %v, want %v", missing, want)
	}
}

func TestMissingProfilesPropagatesListError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		http.Error(w, "boom", http.StatusInternalServerError)
	}))
	t.Cleanup(srv.Close)

	p, err := loomtypesafe.New("key", loomtypesafe.WithBaseURL(srv.URL))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := p.MissingProfiles(t.Context()); err == nil {
		t.Fatal("expected list error to be returned")
	}
}

func TestLiveModelsHaveProfiles(t *testing.T) {
	key := os.Getenv("TYPESAFE_API_KEY")
	if key == "" {
		t.Skip("TYPESAFE_API_KEY is not set")
	}

	p, err := loomtypesafe.NewDefault()
	if err != nil {
		t.Fatal(err)
	}
	missing, err := p.MissingProfiles(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if len(missing) > 0 {
		t.Fatalf("models returned by the API without a profile: %v (regenerate profiles.gen.go or update profiles.go)", missing)
	}
}
