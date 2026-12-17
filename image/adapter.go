package image

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
)

var (
	_ Provider         = (*llmProvider)(nil)
	_ profile.Provider = (*llmProvider)(nil)
)

type llmProvider struct {
	model *llm.Model
}

// NewLLMProvider wraps an image-capable [*llm.Model] (such as Gemini image models,
// Antigravity, or OpenAI Responses with image_generation enabled) as an image [Provider].
func NewLLMProvider(model *llm.Model) (Provider, error) {
	if model == nil {
		return nil, errors.New("image: llm model cannot be nil")
	}
	return &llmProvider{model: model}, nil
}

// FromLLM wraps an image-capable [*llm.Model] into an [*image.Model], preserving
// the underlying model name, provider profile, and optional [ModelConfig].
func FromLLM(model *llm.Model, config ...*ModelConfig) (*Model, error) {
	provider, err := NewLLMProvider(model)
	if err != nil {
		return nil, err
	}

	var cfg *ModelConfig
	if len(config) > 0 {
		cfg = config[0]
	}

	name := model.Name()
	if name == "" {
		name = "llm"
	}

	m, err := NewModel(provider, name, cfg)
	if err != nil {
		return nil, err
	}
	if prof := model.Profile(); prof != nil {
		m = m.WithProfile(prof)
	}
	return m, nil
}

// Name returns the underlying LLM provider identifier.
func (p *llmProvider) Name() string {
	if p.model != nil && p.model.Provider() != nil && p.model.Provider().Name() != "" {
		return p.model.Provider().Name()
	}
	return "llm"
}

// GetProfile returns the model profile from the underlying LLM model or provider.
func (p *llmProvider) GetProfile(id string) (profile.Profile, bool) {
	if p.model == nil {
		return profile.Profile{}, false
	}
	if prof := p.model.Profile(); prof != nil && (id == "" || id == p.model.Name() || id == prof.ID || id == prof.Name) {
		return *prof, true
	}
	if lp := p.model.Provider(); lp != nil {
		return lp.GetProfile(id)
	}
	return profile.Profile{}, false
}

// GenerateImages invokes the wrapped [*llm.Model] with a multimodal user message
// and extracts generated images from the assistant response.
func (p *llmProvider) GenerateImages(ctx context.Context, req *Request) (*Response, error) {
	if req == nil {
		return nil, errors.New("image: request cannot be nil")
	}

	promptText := req.Input.Prompt
	if req.Input.NegativePrompt != "" {
		if promptText != "" {
			promptText += "\n\n"
		}
		promptText += "Avoid: " + req.Input.NegativePrompt
	}

	capHint := len(req.Input.Images)
	if promptText != "" {
		capHint++
	}
	if req.Input.Mask != nil {
		capHint++
	}
	userBlocks := make([]message.Block, 0, capHint)
	if promptText != "" {
		userBlocks = append(userBlocks, &message.TextBlock{Text: promptText})
	}
	for _, img := range req.Input.Images {
		imgCopy := img
		imgCopy.Data = slices.Clone(img.Data)
		imgCopy.Extras = maps.Clone(img.Extras)
		userBlocks = append(userBlocks, &imgCopy)
	}
	if req.Input.Mask != nil {
		maskCopy := *req.Input.Mask
		maskCopy.Data = slices.Clone(req.Input.Mask.Data)
		maskCopy.Extras = maps.Clone(req.Input.Mask.Extras)
		userBlocks = append(userBlocks, &maskCopy)
	}

	userMsg := message.NewUser(userBlocks...)

	var callOpts []llm.CallOption
	for _, ext := range req.Extensions {
		if llmExt, ok := ext.(llm.Extension); ok {
			callOpts = append(callOpts, llm.WithExtensionOption(llmExt))
		}
	}

	resp, err := p.model.Invoke(ctx, []message.Message{userMsg}, callOpts...)
	if err != nil {
		return nil, err
	}

	modelName := p.model.Name()
	if modelName == "" {
		modelName = req.Model
	}

	out := &Response{
		Model: modelName,
	}
	if resp == nil {
		return out, nil
	}

	if resp.Metrics != nil {
		metricsCopy := *resp.Metrics
		out.Metrics = &metricsCopy
	}

	var unpairedRevisedPrompts []string
	var serverToolErr string

	for _, blk := range resp.Content {
		switch b := blk.(type) {
		case *message.ImageBlock:
			if b == nil || isThoughtImage(b) {
				continue
			}
			out.Images = append(out.Images, generatedFromBlock(b, ""))

		case *message.ServerToolResult:
			if b == nil {
				continue
			}
			var rp string
			if b.Name == "image_generation" {
				rp = extractRevisedPrompt(b.Output)
				if b.IsError && serverToolErr == "" {
					serverToolErr = extractServerToolError(b.Output)
				}
			}

			nestedCount := 0
			for _, nested := range b.Content {
				img, ok := nested.(*message.ImageBlock)
				if !ok || img == nil || isThoughtImage(img) {
					continue
				}
				out.Images = append(out.Images, generatedFromBlock(img, rp))
				nestedCount++
			}
			if nestedCount == 0 && rp != "" {
				unpairedRevisedPrompts = append(unpairedRevisedPrompts, rp)
			}
		}
	}

	// Associate any standalone ServerToolResult revised prompts with top-level images.
	if len(unpairedRevisedPrompts) > 0 {
		idx := 0
		for i := range out.Images {
			if idx >= len(unpairedRevisedPrompts) {
				break
			}
			if out.Images[i].RevisedPrompt == "" {
				out.Images[i].RevisedPrompt = unpairedRevisedPrompts[idx]
				idx++
			}
		}
	}

	if len(out.Images) == 0 && serverToolErr != "" {
		return nil, fmt.Errorf("image: %s", serverToolErr)
	}

	return out, nil
}

func isThoughtImage(img *message.ImageBlock) bool {
	if img == nil || img.Extras == nil {
		return false
	}
	thought, ok := img.Extras["thought"].(bool)
	return ok && thought
}

func generatedFromBlock(img *message.ImageBlock, revisedPrompt string) Generated {
	var metadata map[string]any
	if len(img.Extras) > 0 {
		metadata = maps.Clone(img.Extras)
	}
	return Generated{
		Data:          slices.Clone(img.Data),
		MIMEType:      img.MIMEType,
		URL:           img.URL,
		RevisedPrompt: revisedPrompt,
		Metadata:      metadata,
	}
}

func extractRevisedPrompt(output any) string {
	outMap, ok := output.(map[string]any)
	if !ok || outMap == nil {
		return ""
	}
	rp, _ := outMap["revised_prompt"].(string)
	return rp
}

func extractServerToolError(output any) string {
	outMap, ok := output.(map[string]any)
	if !ok || outMap == nil {
		return "image_generation server tool failed"
	}
	if errMap, ok := outMap["error"].(map[string]any); ok {
		if msg, ok := errMap["message"].(string); ok && msg != "" {
			return msg
		}
		if code, ok := errMap["code"].(string); ok && code != "" {
			return code
		}
	}
	return "image_generation server tool failed"
}
