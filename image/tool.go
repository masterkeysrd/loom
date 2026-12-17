package image

import (
	"context"
	"errors"
	"strings"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/tool"
)

const (
	defaultToolName        = "generate_image"
	defaultToolTitle       = "Image Generator"
	defaultToolDescription = "Generate images from a text prompt."
)

// ToolConfig configures the [*tool.Tool] produced by [Model.AsTool].
type ToolConfig struct {
	Name        string
	Title       string
	Description string
	ToolOptions []tool.Option
}

// ToolInput defines the JSON-schema arguments accepted by the generated image tool.
type ToolInput struct {
	Prompt      string `json:"prompt" jsonschema:"Text prompt describing the image to generate."`
	Count       int    `json:"count,omitempty" jsonschema:"Number of images to generate."`
	Size        string `json:"size,omitempty" jsonschema:"Output image dimensions (e.g. 1024x1024)."`
	AspectRatio string `json:"aspect_ratio,omitempty" jsonschema:"Output aspect ratio (e.g. 16:9, 1:1)."`
	Quality     string `json:"quality,omitempty" jsonschema:"Rendering quality level (e.g. standard, hd, high)."`
	Format      string `json:"format,omitempty" jsonschema:"Output image format (e.g. png, jpeg, webp)."`
}

// Validate enforces that the prompt is non-empty.
func (in ToolInput) Validate() error {
	if strings.TrimSpace(in.Prompt) == "" {
		return errors.New("prompt cannot be empty")
	}
	return nil
}

// ToolOutput is the structured result returned by [Model.AsTool].
// It implements [tool.ContentProvider] so generated [*message.ImageBlock]s and
// any revised prompt summary are delivered directly in tool message content.
type ToolOutput struct {
	Count          int      `json:"count"`
	RevisedPrompts []string `json:"revised_prompts,omitempty"`
	content        message.Content
}

// ToolContent returns the multimodal content blocks produced by the tool call.
func (o ToolOutput) ToolContent() message.Content {
	return o.content
}

// AsTool wraps the [Model] as a callable [*tool.Tool] suitable for registration
// on LLM agents and tool containers.
func (m *Model) AsTool(cfg ...ToolConfig) (*tool.Tool, error) {
	if m == nil {
		return nil, errors.New("image: model cannot be nil")
	}

	var toolCfg ToolConfig
	if len(cfg) > 0 {
		toolCfg = cfg[0]
	}

	name := toolCfg.Name
	if name == "" {
		name = defaultToolName
	}
	title := toolCfg.Title
	if title == "" {
		title = defaultToolTitle
	}
	description := toolCfg.Description
	if description == "" {
		description = defaultToolDescription
	}

	handler := func(ctx context.Context, in ToolInput) (ToolOutput, error) {
		resp, err := m.Invoke(ctx, &Request{
			Input: Input{Prompt: in.Prompt},
			Output: OutputConfig{
				Count:       in.Count,
				Size:        in.Size,
				AspectRatio: in.AspectRatio,
				Quality:     in.Quality,
				Format:      in.Format,
			},
		})
		if err != nil {
			return ToolOutput{}, err
		}

		content := resp.Blocks()
		var revised []string
		for _, img := range resp.Images {
			if img.RevisedPrompt != "" {
				revised = append(revised, img.RevisedPrompt)
			}
		}
		if len(revised) > 0 {
			content = append(content, &message.TextBlock{
				Text: "Revised prompt: " + strings.Join(revised, "\n"),
			})
		}

		return ToolOutput{
			Count:          len(resp.Images),
			RevisedPrompts: revised,
			content:        content,
		}, nil
	}

	return tool.New(name, title, description, handler, toolCfg.ToolOptions...)
}
