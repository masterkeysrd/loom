package main

import (
	"strings"
	"testing"
)

func TestValidateSelection(t *testing.T) {
	cases := []struct {
		name                  string
		source, provider, lab string
		wantErr               bool
	}{
		{"api provider", "api", "openai", "", false},
		{"api missing provider", "api", "", "", true},
		{"api with lab", "api", "openai", "x", true},
		{"models lab", "models", "", "typesafe", false},
		{"models missing lab", "models", "", "", true},
		{"models with provider", "models", "openai", "typesafe", true},
		{"catalog provider", "catalog", "openai", "", false},
		{"catalog lab", "catalog", "", "typesafe", false},
		{"catalog both", "catalog", "openai", "typesafe", true},
		{"catalog neither", "catalog", "", "", true},
		{"unknown", "nope", "openai", "", true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := validateSelection(tc.source, tc.provider, tc.lab)
			if (err != nil) != tc.wantErr {
				t.Fatalf("err = %v, wantErr %v", err, tc.wantErr)
			}
		})
	}
}

const apiPayload = `{"openai":{"models":{"b":{"id":"b","name":"B"},"a":{"id":"a","name":"A"}}}}`

const modelsPayload = `{
	"typesafe/jev-1.16.0":{"id":"typesafe/jev-1.16.0","type":"decision","name":"Jev 1.16"},
	"typesafe/jev-1.14.0":{"id":"typesafe/jev-1.14.0","type":"decision","name":"Jev 1.14"},
	"other/model":{"id":"other/model","name":"Other"}
}`

const catalogPayload = `{
	"providers":{"vercel":{"models":{"x":{"id":"x","name":"X"}}}},
	"models":{"typesafe/jev-1.16.0":{"id":"typesafe/jev-1.16.0","type":"decision","name":"Jev 1.16"}}
}`

func ids(models []modelEntry) []string {
	out := make([]string, len(models))
	for i, m := range models {
		out[i] = m.ID
	}
	return out
}

func TestSelectModels(t *testing.T) {
	t.Run("api sorted by id", func(t *testing.T) {
		got, err := selectModels(strings.NewReader(apiPayload), sourceAPI, "openai", "")
		if err != nil {
			t.Fatal(err)
		}
		if g := strings.Join(ids(got), ","); g != "a,b" {
			t.Fatalf("ids = %s", g)
		}
	})

	t.Run("api unknown provider", func(t *testing.T) {
		if _, err := selectModels(strings.NewReader(apiPayload), sourceAPI, "typesafe", ""); err == nil {
			t.Fatal("expected provider not found error")
		}
	})

	t.Run("models lab strips prefix and filters", func(t *testing.T) {
		got, err := selectModels(strings.NewReader(modelsPayload), sourceModels, "", "typesafe")
		if err != nil {
			t.Fatal(err)
		}
		if g := strings.Join(ids(got), ","); g != "jev-1.14.0,jev-1.16.0" {
			t.Fatalf("ids = %s", g)
		}
		if !got[0].IsDecision() {
			t.Fatal("expected decision model")
		}
	})

	t.Run("models unknown lab", func(t *testing.T) {
		if _, err := selectModels(strings.NewReader(modelsPayload), sourceModels, "", "nobody"); err == nil {
			t.Fatal("expected no models error")
		}
	})

	t.Run("catalog provider", func(t *testing.T) {
		got, err := selectModels(strings.NewReader(catalogPayload), sourceCatalog, "vercel", "")
		if err != nil {
			t.Fatal(err)
		}
		if g := strings.Join(ids(got), ","); g != "x" {
			t.Fatalf("ids = %s", g)
		}
	})

	t.Run("catalog lab", func(t *testing.T) {
		got, err := selectModels(strings.NewReader(catalogPayload), sourceCatalog, "", "typesafe")
		if err != nil {
			t.Fatal(err)
		}
		if g := strings.Join(ids(got), ","); g != "jev-1.16.0" {
			t.Fatalf("ids = %s", g)
		}
	})

	t.Run("malformed json", func(t *testing.T) {
		if _, err := selectModels(strings.NewReader("{"), sourceModels, "", "typesafe"); err == nil {
			t.Fatal("expected decode error")
		}
	})
}
