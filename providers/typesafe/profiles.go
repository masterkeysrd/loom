package loomtypesafe

import (
	"context"
	"sort"

	"github.com/masterkeysrd/loom/profile"
)

//go:generate loomgen llm-profiles -source=models -lab=typesafe -out=profiles.gen.go -pkg=loomtypesafe
//go:generate loomgen openapi-types -url=https://api.typesafe.ai/openapi.json -out=wire.gen.go -pkg=loomtypesafe

const (
	ModelJevLatest  = "jev-latest"
	ModelJevPreview = "jev-preview"
	ModelJev1_16_0  = "jev-1.16.0"
	ModelJev1_14_0  = "jev-1.14.0"
	ModelJev1_13_0  = "jev-1.13.0"
)

const standardInputPrice = 0.042

type ModelLimits = profile.Limits
type ModelCost = profile.Pricing
type ModelModalities = profile.Modalities
type ModelCapabilities = profile.Capabilities

var models = buildProfiles()

func buildProfiles() map[string]profile.Profile {
	out := make(map[string]profile.Profile, len(staticProfiles)+1)
	for id, prof := range staticProfiles {
		prof.Pricing.Input = standardInputPrice
		out[id] = prof
	}

	if base, ok := out[ModelJev1_16_0]; ok {
		preview := base
		preview.ID = ModelJevPreview
		preview.Name = "Jev Preview"
		out[ModelJevPreview] = preview
	}
	return out
}

// OverrideProfile stores a custom profile for id, shadowing any static entry
// with the same ID.
func (p *Provider) OverrideProfile(id string, prof profile.Profile) {
	if p == nil {
		return
	}
	p.overrides.Store(id, prof)
}

// GetProfile looks up and returns the model profile for the given model ID.
func (p *Provider) GetProfile(id string) (profile.Profile, bool) {
	if p != nil {
		if v, ok := p.overrides.Load(id); ok {
			return v.(profile.Profile), true
		}
	}
	prof, ok := models[id]
	return prof, ok
}

// MissingProfiles lists the model names returned by the TypeSafe AI models
// endpoint that have neither a static profile nor an override, sorted by name.
func (p *Provider) MissingProfiles(ctx context.Context) ([]string, error) {
	infos, err := p.ListModels(ctx)
	if err != nil {
		return nil, err
	}

	var missing []string
	for _, info := range infos {
		if _, ok := p.GetProfile(info.Name); !ok {
			missing = append(missing, info.Name)
		}
	}
	sort.Strings(missing)
	return missing, nil
}
