package loomopenai

import (
	"slices"

	"github.com/masterkeysrd/loom/profile"
)

var staticProfileOverrides = map[string]func(profile.Profile) profile.Profile{
	"gpt-6-luna": func(p profile.Profile) profile.Profile {
		p.Capabilities.Decision = true
		return p
	},
	"gpt-6.3-astra": func(p profile.Profile) profile.Profile {
		if !slices.Contains(p.Modalities.Inputs, profile.ModalityVideo) {
			p.Modalities.Inputs = append(slices.Clone(p.Modalities.Inputs), profile.ModalityVideo)
		}
		return p
	},
}
