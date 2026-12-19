package loomtypesafe

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"strings"

	"github.com/google/uuid"
	"github.com/masterkeysrd/loom/decision"
	"github.com/masterkeysrd/loom/internal/collection"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
)

const (
	// ImagesHeader is the request header TypeSafe requires on every request that
	// carries an image or a Box question.
	ImagesHeader = "TypeSafe-Danger-Zone-Images"

	imageRefPrefix = "loom-image-"

	// unnamedContentKey holds the blocks without a name when at least one block
	// of the input is named, so named blocks can become object keys.
	unnamedContentKey = "content"
)

// imageFormat maps an image block to the asset format TypeSafe accepts (png or
// jpg), sniffing the content type when the block does not declare one.
func imageFormat(img message.ImageBlock) (string, bool) {
	mime := strings.ToLower(strings.TrimSpace(img.MIMEType))
	if i := strings.IndexByte(mime, ';'); i >= 0 {
		mime = strings.TrimSpace(mime[:i])
	}
	if mime == "" && len(img.Data) > 0 {
		mime = http.DetectContentType(img.Data)
	}
	switch mime {
	case "image/png":
		return "png", true
	case "image/jpeg", "image/jpg":
		return "jpg", true
	default:
		return "", false
	}
}

// validateContent rejects blocks the provider cannot carry: audio and video, and
// images that are not inline PNG or JPEG bytes.
func (p *Provider) validateContent(model string, content message.Content) error {
	imageIndex := 0
	for _, block := range content {
		switch b := block.(type) {
		case *message.ImageBlock:
			if b == nil || len(b.Data) == 0 {
				return profile.NewUnsupportedModalityError(p.Name(), model, profile.ModalityImage,
					fmt.Sprintf("image %d must carry inline bytes in Data; URL and FileID images are not supported", imageIndex))
			}
			if _, ok := imageFormat(*b); !ok {
				return profile.NewUnsupportedModalityError(p.Name(), model, profile.ModalityImage,
					fmt.Sprintf("image %d has unsupported content type %q; only PNG and JPEG are supported", imageIndex, b.MIMEType))
			}
			imageIndex++
		case *message.AudioBlock:
			return profile.NewUnsupportedModalityError(p.Name(), model, profile.ModalityAudio, "typesafe provider does not support audio inputs")
		case *message.VideoBlock:
			return profile.NewUnsupportedModalityError(p.Name(), model, profile.ModalityVideo, "typesafe provider does not support video inputs")
		case *message.DocumentBlock:
			return profile.NewUnsupportedModalityError(p.Name(), model, profile.ModalityPDF, "typesafe provider does not support document inputs")
		case *message.TextBlock, *message.StructuredBlock:
		default:
			return fmt.Errorf("typesafe: unsupported content block %T", block)
		}
	}
	return nil
}

// validateBoxQuestions enforces the documented requirements for Box questions.
func (p *Provider) validateBoxQuestions(request *decision.Request) error {
	for _, q := range request.Questions {
		if q.Kind() != decision.QuestionBox {
			continue
		}
		if len(request.Input.Images()) == 0 {
			return fmt.Errorf("typesafe: box question %q requires at least one image in the input", q.Meta().Name)
		}
		if !modelSupportsBox(request.Model) {
			return profile.NewUnsupportedCapabilityError(p.Name(), request.Model, "box", "Box questions require Jev 1.14 or later")
		}
	}
	return nil
}

// modelSupportsBox reports whether model can answer Box questions. Only Jev 1.13
// is known not to; unknown names are allowed so new releases work immediately.
func modelSupportsBox(model string) bool {
	return !strings.HasPrefix(strings.ToLower(model), "jev-1.13")
}

func hasBoxQuestion(questions []decision.Question) bool {
	for _, q := range questions {
		if q.Kind() == decision.QuestionBox {
			return true
		}
	}
	return false
}

// imagePart is one image sent as its own multipart file part.
type imagePart struct {
	name        string
	contentType string
	data        []byte
}

type assetEntry struct {
	ref    string
	format string
	data   []byte
}

// assetSet collects the distinct images of a request. An image used in several
// places is uploaded once and referenced each time.
type assetSet struct {
	byContent map[string]string
	entries   []assetEntry
}

func newAssetSet() *assetSet {
	return &assetSet{byContent: make(map[string]string)}
}

// ref returns the asset reference standing for img, registering it on first use.
func (a *assetSet) ref(img *message.ImageBlock) (string, error) {
	format, ok := imageFormat(*img)
	if !ok {
		return "", fmt.Errorf("typesafe: image has unsupported content type %q", img.MIMEType)
	}
	key := format + "|" + string(img.Data)
	if ref, seen := a.byContent[key]; seen {
		return ref, nil
	}
	ref := imageRefPrefix + uuid.NewString()
	a.byContent[key] = ref
	a.entries = append(a.entries, assetEntry{ref: ref, format: format, data: img.Data})
	return ref, nil
}

func (a *assetSet) len() int { return len(a.entries) }

// build returns the wire assets and, when there is more than one image, the
// multipart file parts that carry them instead of base64 in the JSON body.
// A single image is embedded as base64, which keeps the request plain JSON.
func (a *assetSet) build() (*collection.OrderedMap[string, asset], []imagePart) {
	if len(a.entries) == 0 {
		return nil, nil
	}
	useParts := len(a.entries) > 1
	assets := &collection.OrderedMap[string, asset]{}
	var parts []imagePart
	for i, e := range a.entries {
		kind := "image"
		format := e.format
		w := asset{Type: &kind, Format: &format}
		if useParts {
			name := fmt.Sprintf("image-%d", i)
			contentType := "image/png"
			if e.format == "jpg" {
				contentType = "image/jpeg"
			}
			w.Part = &name
			parts = append(parts, imagePart{name: name, contentType: contentType, data: e.data})
		} else {
			data := base64.StdEncoding.EncodeToString(e.data)
			w.DataBase64 = &data
		}
		assets.Set(e.ref, w)
	}
	return assets, parts
}

// buildMultipartBody encodes the JSON request as the first part, named
// "request", followed by one file part per image.
func buildMultipartBody(requestJSON []byte, parts []imagePart) ([]byte, string, error) {
	var buf bytes.Buffer
	mw := multipart.NewWriter(&buf)

	head := textproto.MIMEHeader{}
	head.Set("Content-Disposition", `form-data; name="request"`)
	head.Set("Content-Type", "application/json")
	w, err := mw.CreatePart(head)
	if err != nil {
		return nil, "", fmt.Errorf("failed to build multipart request: %w", err)
	}
	if _, err := w.Write(requestJSON); err != nil {
		return nil, "", fmt.Errorf("failed to build multipart request: %w", err)
	}

	for _, part := range parts {
		h := textproto.MIMEHeader{}
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name=%q; filename=%q`, part.name, part.name))
		h.Set("Content-Type", part.contentType)
		w, err := mw.CreatePart(h)
		if err != nil {
			return nil, "", fmt.Errorf("failed to build multipart request: %w", err)
		}
		if _, err := w.Write(part.data); err != nil {
			return nil, "", fmt.Errorf("failed to build multipart request: %w", err)
		}
	}
	if err := mw.Close(); err != nil {
		return nil, "", fmt.Errorf("failed to build multipart request: %w", err)
	}
	return buf.Bytes(), mw.FormDataContentType(), nil
}

// blockName returns the name set through [message.ExtraNameKey], if any.
func blockName(block message.Block) string {
	var extras map[string]any
	switch b := block.(type) {
	case *message.TextBlock:
		extras = b.Extras
	case *message.StructuredBlock:
		extras = b.Extras
	case *message.ImageBlock:
		extras = b.Extras
	}
	name, _ := extras[message.ExtraNameKey].(string)
	return name
}

// encodeBlock returns the JSON a block contributes to the state or to question
// instructions: text as a string, structured data as is, and an image as the
// reference of its asset.
func encodeBlock(block message.Block, assets *assetSet) (jsonValue, error) {
	switch b := block.(type) {
	case *message.TextBlock:
		if b == nil {
			return nil, errors.New("typesafe: nil text block")
		}
		return jsonString(b.Text), nil
	case *message.StructuredBlock:
		if b == nil {
			return nil, errors.New("typesafe: nil structured block")
		}
		if len(b.Value) == 0 {
			return jsonValue("null"), nil
		}
		return jsonValue(b.Value), nil
	case *message.ImageBlock:
		if b == nil {
			return nil, errors.New("typesafe: nil image block")
		}
		ref, err := assets.ref(b)
		if err != nil {
			return nil, err
		}
		return jsonString(ref), nil
	default:
		return nil, fmt.Errorf("typesafe: unsupported content block %T", block)
	}
}

// encodeContent encodes content as the value of the request state or of a
// question's instructions.
//
//   - Empty content is an empty string.
//   - A single unnamed text block is a string, and a single unnamed structured
//     block is its value.
//   - Several unnamed blocks are an array, so questions address them by
//     position, such as `state[1]`.
//   - When any block is named through [message.ExtraNameKey], named blocks
//     become object keys and the unnamed ones are collected under "content".
func encodeContent(content message.Content, assets *assetSet) (jsonValue, error) {
	if len(content) == 0 {
		return jsonString(""), nil
	}

	values := make([]jsonValue, len(content))
	names := make([]string, len(content))
	named := false
	for i, block := range content {
		v, err := encodeBlock(block, assets)
		if err != nil {
			return nil, err
		}
		values[i] = v
		names[i] = blockName(block)
		named = named || names[i] != ""
	}

	if !named {
		if len(values) == 1 {
			return values[0], nil
		}
		return json.Marshal(values)
	}

	obj := collection.OrderedMap[string, jsonValue]{}
	var unnamed []jsonValue
	for i, v := range values {
		if names[i] == "" {
			unnamed = append(unnamed, v)
			continue
		}
		if names[i] == unnamedContentKey {
			return nil, fmt.Errorf("typesafe: block name %q is reserved", unnamedContentKey)
		}
		if _, dup := obj.Get(names[i]); dup {
			return nil, fmt.Errorf("typesafe: duplicate block name %q", names[i])
		}
		obj.Set(names[i], v)
	}
	if len(unnamed) > 0 {
		arr, err := json.Marshal(unnamed)
		if err != nil {
			return nil, err
		}
		obj.Set(unnamedContentKey, arr)
	}
	return json.Marshal(obj)
}
