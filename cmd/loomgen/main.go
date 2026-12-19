package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"go/format"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"text/template"
)

func main() {
	args := os.Args
	if len(args) < 2 {
		fmt.Println("Usage: loomgen <command> [flags]")
		os.Exit(1)
	}

	switch args[1] {
	case "llm-profiles":
		if err := generateLLMProfiles(); err != nil {
			fmt.Printf("Error generating LLM profiles: %v\n", err)
			os.Exit(1)
		}
	case "openapi-types":
		if err := generateOpenAPITypes(); err != nil {
			fmt.Printf("Error generating OpenAPI types: %v\n", err)
			os.Exit(1)
		}
	default:
		fmt.Printf("Unknown command: %s\n", args[1])
		os.Exit(1)
	}
}

const (
	sourceAPI     = "api"
	sourceModels  = "models"
	sourceCatalog = "catalog"
)

var modelsDevURLs = map[string]string{
	sourceAPI:     "https://models.dev/api.json?type=all",
	sourceModels:  "https://models.dev/models.json?type=all",
	sourceCatalog: "https://models.dev/catalog.json?type=all",
}

func generateLLMProfiles() error {
	flagSet := flag.NewFlagSet("llm-profiles", flag.ExitOnError)
	var (
		pkg      string
		provider string
		lab      string
		source   string
		output   string
	)

	flagSet.StringVar(&source, "source", sourceAPI, "models.dev source: 'api' (per provider), 'models' (canonical per lab) or 'catalog' (both)")
	flagSet.StringVar(&provider, "provider", "", "LLM provider (e.g., 'ollama', 'anthropic'); used by -source=api and -source=catalog")
	flagSet.StringVar(&lab, "lab", "", "canonical model lab (e.g., 'typesafe'); used by -source=models and -source=catalog")
	flagSet.StringVar(&output, "out", "profiles.gen.go", "Output file name")
	flagSet.StringVar(&pkg, "pkg", os.Getenv("GOPACKAGE"), "Target package name")

	if err := flagSet.Parse(os.Args[2:]); err != nil {
		return err
	}

	if pkg == "" {
		flagSet.Usage()
		return fmt.Errorf("missing required flag: -pkg")
	}
	if err := validateSelection(source, provider, lab); err != nil {
		flagSet.Usage()
		return err
	}

	target := provider
	if lab != "" {
		target = lab
	}
	fmt.Printf("Fetching profiles for %q from models.dev (%s)...\n", target, source)
	req, err := http.NewRequest(http.MethodGet, modelsDevURLs[source], nil)
	if err != nil {
		return fmt.Errorf("request creation failed: %w", err)
	}
	req.Header.Set("User-Agent", "loomgen/1.0")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("fetch failed: %w", err)
	}
	defer func() { _ = resp.Body.Close() }()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("fetch failed: unexpected status %s", resp.Status)
	}

	models, err := selectModels(resp.Body, source, provider, lab)
	if err != nil {
		return err
	}

	type templateData struct {
		Package string
		Models  []modelEntry
	}
	tData := templateData{Package: pkg, Models: models}

	buf := &bytes.Buffer{}
	if err := profileTemplate.Execute(buf, tData); err != nil {
		return fmt.Errorf("template execution failed: %w", err)
	}

	formatted, err := format.Source(buf.Bytes())
	if err != nil {
		return fmt.Errorf("code formatting failed: %w", err)
	}

	f, err := os.Create(output)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()

	if _, err := f.Write(formatted); err != nil {
		return err
	}

	return f.Close()
}

func validateSelection(source, provider, lab string) error {
	switch source {
	case sourceAPI:
		if provider == "" {
			return fmt.Errorf("-source=api requires -provider")
		}
		if lab != "" {
			return fmt.Errorf("-source=api does not accept -lab")
		}
	case sourceModels:
		if lab == "" {
			return fmt.Errorf("-source=models requires -lab")
		}
		if provider != "" {
			return fmt.Errorf("-source=models does not accept -provider")
		}
	case sourceCatalog:
		if (provider == "") == (lab == "") {
			return fmt.Errorf("-source=catalog requires exactly one of -provider or -lab")
		}
	default:
		return fmt.Errorf("unknown -source %q (want api, models or catalog)", source)
	}
	return nil
}

type catalogEntry struct {
	Providers map[string]providerEntry `json:"providers"`
	Models    map[string]modelEntry    `json:"models"`
}

// selectModels decodes a models.dev payload of the given source and returns the
// requested provider or lab models sorted by ID. Lab models drop the "<lab>/"
// prefix from their IDs so they match the identifiers the provider accepts.
func selectModels(r io.Reader, source, provider, lab string) ([]modelEntry, error) {
	var models []modelEntry

	switch source {
	case sourceAPI:
		var all map[string]providerEntry
		if err := json.NewDecoder(r).Decode(&all); err != nil {
			return nil, fmt.Errorf("decode failed: %w", err)
		}
		data, ok := all[provider]
		if !ok {
			return nil, fmt.Errorf("provider %q not found", provider)
		}
		models = collectProviderModels(data)

	case sourceModels:
		var all map[string]modelEntry
		if err := json.NewDecoder(r).Decode(&all); err != nil {
			return nil, fmt.Errorf("decode failed: %w", err)
		}
		models = collectLabModels(all, lab)

	case sourceCatalog:
		var cat catalogEntry
		if err := json.NewDecoder(r).Decode(&cat); err != nil {
			return nil, fmt.Errorf("decode failed: %w", err)
		}
		if provider != "" {
			data, ok := cat.Providers[provider]
			if !ok {
				return nil, fmt.Errorf("provider %q not found", provider)
			}
			models = collectProviderModels(data)
		} else {
			models = collectLabModels(cat.Models, lab)
		}

	default:
		return nil, fmt.Errorf("unknown -source %q", source)
	}

	if len(models) == 0 {
		target := provider
		if lab != "" {
			target = lab
		}
		return nil, fmt.Errorf("no models found for %q", target)
	}

	sort.Slice(models, func(i, j int) bool { return models[i].ID < models[j].ID })
	return models, nil
}

func collectProviderModels(data providerEntry) []modelEntry {
	models := make([]modelEntry, 0, len(data.Models))
	for _, m := range data.Models {
		models = append(models, m)
	}
	return models
}

func collectLabModels(all map[string]modelEntry, lab string) []modelEntry {
	prefix := lab + "/"
	var models []modelEntry
	for key, m := range all {
		if !strings.HasPrefix(key, prefix) {
			continue
		}
		m.ID = strings.TrimPrefix(m.ID, prefix)
		if m.ID == "" {
			m.ID = strings.TrimPrefix(key, prefix)
		}
		models = append(models, m)
	}
	return models
}

type providerEntry struct {
	Models map[string]modelEntry `json:"models"`
}

type modelEntry struct {
	ID               string `json:"id"`
	Type             string `json:"type"`
	Name             string `json:"name"`
	Description      string `json:"description"`
	Family           string `json:"family"`
	Knowledge        string `json:"knowledge"`
	ReleaseDate      string `json:"release_date"`
	LastUpdated      string `json:"last_updated"`
	Attachment       bool   `json:"attachment"`
	Reasoning        bool   `json:"reasoning"`
	ReasoningOptions []struct {
		Type    string   `json:"type"`
		Values  []string `json:"values"`
		Default string   `json:"default"`
		Min     int      `json:"min"`
		Max     int      `json:"max"`
	} `json:"reasoning_options"`
	ToolCall    bool `json:"tool_call"`
	Temperature bool `json:"temperature"`
	Modalities  struct {
		Input  []string `json:"input"`
		Output []string `json:"output"`
	} `json:"modalities"`
	Limit struct {
		Context int `json:"context"`
		Output  int `json:"output"`
	} `json:"limit"`
	OpenWeights bool `json:"open_weights,omitempty"`
	// Cost reads pricing tiers from "tiers" ONLY. The legacy
	// "context_over_200k" field is derived from tiers by models.dev and is
	// intentionally not parsed.
	Cost struct {
		Input      float64 `json:"input"`
		Output     float64 `json:"output"`
		CacheRead  float64 `json:"cache_read"`
		CacheWrite float64 `json:"cache_write"`
		Tiers      []struct {
			Input      float64 `json:"input"`
			Output     float64 `json:"output"`
			CacheRead  float64 `json:"cache_read"`
			CacheWrite float64 `json:"cache_write"`
			Tier       struct {
				Type string `json:"type"`
				Size int    `json:"size"`
			} `json:"tier"`
		} `json:"tiers"`
	} `json:"cost"`
}

func (m modelEntry) IsCompletion() bool {
	return m.Type == "" && !m.IsEmbedding()
}

func (m modelEntry) IsDecision() bool {
	return m.Type == "decision"
}

func (m modelEntry) IsEmbedding() bool {
	if m.Type == "embedding" || strings.Contains(m.ID, "embedding") {
		return true
	}
	return slices.Contains(m.Modalities.Output, "embedding")
}

func (m modelEntry) OutputLimit() int {
	if m.IsEmbedding() {
		return 0
	}
	return m.Limit.Output
}

func (m modelEntry) DimensionsLimit() int {
	if m.IsEmbedding() && m.Limit.Output > 1 {
		return m.Limit.Output
	}
	return 0
}

var profileTemplate = template.Must(template.New("").
	Funcs(template.FuncMap{
		"format_modality":  formatModality,
		"format_tier_type": formatTierType,
		"tier_label":       tierLabel,
		"print_command":    printCommand,
	}).
	Parse(`// Code generated by loomgen; DO NOT EDIT.
// This file was generated by running the command:
//   {{ print_command }}

package {{.Package}}

import "github.com/masterkeysrd/loom/profile"

var staticProfiles = map[string]profile.Profile{
{{- range .Models }}
	{{ printf "%q" .ID }}: {
		ID:          {{ printf "%q" .ID }},
		Name:        {{ printf "%q" .Name }},
		{{- if .Description }}
		Description: {{ printf "%q" .Description }},
		{{- end }}
		Family:      {{ printf "%q" .Family }},
		{{- if .Knowledge }}
		Knowledge:   {{ printf "%q" .Knowledge }},
		{{- end }}
		{{- if .ReleaseDate }}
		ReleaseDate: {{ printf "%q" .ReleaseDate }},
		{{- end }}
		{{- if .LastUpdated }}
		LastUpdated: {{ printf "%q" .LastUpdated }},
		{{- end }}
		Capabilities: profile.Capabilities{
			Completion:  {{ .IsCompletion }},
			Decision:    {{ .IsDecision }},
			Embedding:   {{ .IsEmbedding }},
			Attachment:  {{ .Attachment }},
			Reasoning:   {{ .Reasoning }},
			ToolCall:    {{ .ToolCall }},
			Temperature: {{ .Temperature }},
			{{- if .ReasoningOptions }}
			ReasoningOptions: []profile.ReasoningOption{
				{{- range .ReasoningOptions }}
				{
					Type: {{ printf "%q" .Type }},
					{{- if .Values }}
					Values: []string{
						{{- range .Values }}
						{{- if . }}
						{{ printf "%q" . }},
						{{- end }}
						{{- end }}
					},
					{{- end }}
					{{- if .Default }}
					Default: {{ printf "%q" .Default }},
					{{- end }}
					{{- if .Min }}
					Min: {{ .Min }},
					{{- end }}
					{{- if .Max }}
					Max: {{ .Max }},
					{{- end }}
				},
				{{- end }}
			},
			{{- end }}
		},
		Limits: profile.Limits{
			Context: {{ .Limit.Context }},
			Output:  {{ .OutputLimit }},
			{{- if .DimensionsLimit }}
			Dimensions: {{ .DimensionsLimit }},
			{{- end }}
		},
		Modalities: profile.Modalities{
			Inputs: []profile.Modality{
				{{- range .Modalities.Input }}
				{{ format_modality . }},
				{{- end }}
			},
			Outputs: []profile.Modality{
				{{- range .Modalities.Output }}
				{{ format_modality . }},
				{{- end }}
			},
		},
		OpenWeights: {{ .OpenWeights }},
		Pricing: profile.Pricing{
			Input:      {{ .Cost.Input }},
			Output:     {{ .Cost.Output }},
			CacheRead:  {{ .Cost.CacheRead }},
			CacheWrite: {{ .Cost.CacheWrite }},
			{{- if .Cost.Tiers }}
			TieredLimits: []profile.TierPricing{
				{{- range .Cost.Tiers }}
				{
					Label:      {{ printf "%q" (tier_label .Tier.Type .Tier.Size) }},
					Condition:  profile.TierCondition{Type: {{ format_tier_type .Tier.Type }}, Size: {{ .Tier.Size }}},
					Input:      {{ .Input }},
					Output:     {{ .Output }},
					CacheRead:  {{ .CacheRead }},
					CacheWrite: {{ .CacheWrite }},
				},
				{{- end }}
			},
			{{- end }}
		},
	},
{{- end }}
}
`))

func formatTierType(t string) string {
	if t == "" || t == "context" {
		return "profile.TierConditionContext"
	}
	return fmt.Sprintf("profile.TierConditionType(%q)", t)
}

// tierLabel generates a stable label, since models.dev tiers carry none.
func tierLabel(t string, size int) string {
	if t == "" {
		t = "context"
	}
	return fmt.Sprintf("%s>%d", t, size)
}

func formatModality(m string) string {
	switch m {
	case "text":
		return "profile.ModalityText"
	case "image":
		return "profile.ModalityImage"
	case "audio":
		return "profile.ModalityAudio"
	case "video":
		return "profile.ModalityVideo"
	case "pdf":
		return "profile.ModalityPDF"
	case "embedding":
		return "profile.ModalityEmbedding"
	default:
		return fmt.Sprintf("// Unknown modality: %q", m)
	}
}

func printCommand() string {
	var cmd strings.Builder
	for i, arg := range os.Args {
		if i == 0 {
			arg = filepath.Base(arg)
		}
		if strings.Contains(arg, " ") {
			fmt.Fprintf(&cmd, "%q ", arg)
		} else {
			cmd.WriteString(arg)
			cmd.WriteString(" ")
		}
	}
	return strings.TrimSpace(cmd.String())
}
