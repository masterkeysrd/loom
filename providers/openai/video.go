package loomopenai

import (
	"encoding/base64"
	"fmt"
	"slices"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/responses"
)

func userHasVideo(m *message.User) bool {
	if m == nil {
		return false
	}
	for _, b := range m.Content {
		if _, ok := b.(*message.VideoBlock); ok {
			return true
		}
	}
	return false
}

func audioFileOnly(b *message.AudioBlock) bool {
	return b != nil && b.FileID != "" && b.URL == "" && len(b.Data) == 0
}

// userNeedsMediaList reports whether a user message can only be expressed with
// the Responses media input list: video references and audio file references.
func userNeedsMediaList(m *message.User) bool {
	if m == nil {
		return false
	}
	for _, b := range m.Content {
		switch v := b.(type) {
		case *message.VideoBlock:
			return true
		case *message.AudioBlock:
			if audioFileOnly(v) {
				return true
			}
		}
	}
	return false
}

func blockHasFileID(b message.Block) bool {
	switch v := b.(type) {
	case *message.ImageBlock:
		return v != nil && v.FileID != ""
	case *message.AudioBlock:
		return v != nil && v.FileID != ""
	case *message.VideoBlock:
		return v != nil && v.FileID != ""
	case *message.DocumentBlock:
		return v != nil && v.FileID != ""
	}
	return false
}

// hasUploadedFileInput reports whether any user message references media by
// file ID or needs the media input list; such requests require the Responses API.
func hasUploadedFileInput(req *llm.Request) bool {
	if req == nil {
		return false
	}
	for _, msg := range req.Messages {
		u, ok := msg.(*message.User)
		if !ok || u == nil {
			continue
		}
		if userNeedsMediaList(u) {
			return true
		}
		if slices.ContainsFunc(u.Content, blockHasFileID) {
			return true
		}
	}
	return false
}

func toResponseMediaUserMessage(model string, m *message.User) (responses.ResponseMediaUserMessageParam, error) {
	var content []responses.ResponseUserInputContentUnionParam
	for _, block := range m.Content {
		switch b := block.(type) {
		case *message.TextBlock:
			if b != nil {
				content = append(content, responses.ResponseUserInputContentParamOfInputText(b.Text))
			}
		case *message.ImageBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return responses.ResponseMediaUserMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityImage, "image block is empty: missing data, url and file id")
			}
			img := responses.ResponseInputImageContentParam{}
			switch {
			case b.FileID != "":
				img.FileID = openai.String(b.FileID)
			case b.URL != "":
				img.ImageURL = openai.String(b.URL)
			default:
				mime := b.MIMEType
				if mime == "" {
					mime = "image/jpeg"
				}
				img.ImageURL = openai.String(fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(b.Data)))
			}
			content = append(content, responses.ResponseUserInputContentUnionParam{OfInputImage: &img})
		case *message.AudioBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return responses.ResponseMediaUserMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityAudio, "audio block is empty: missing data, url and file id")
			}
			if b.FileID != "" {
				content = append(content, responses.ResponseUserInputContentParamOfAudioFile(b.FileID))
				continue
			}
			url := b.URL
			if url == "" {
				mime := b.MIMEType
				if mime == "" {
					mime = "audio/wav"
				}
				url = fmt.Sprintf("data:%s;base64,%s", mime, base64.StdEncoding.EncodeToString(b.Data))
			}
			content = append(content, responses.ResponseUserInputContentParamOfAudioURL(url))
		case *message.VideoBlock:
			if b == nil || b.FileID == "" {
				return responses.ResponseMediaUserMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityVideo,
					"openai video input requires VideoBlock.FileID: upload the video with the Files API (purpose \"user_data\") and set the returned file ID")
			}
			content = append(content, responses.ResponseUserInputContentParamOfHostedVideoReference(b.FileID))
		case *message.DocumentBlock:
			if b == nil || (b.URL == "" && len(b.Data) == 0 && b.FileID == "") {
				return responses.ResponseMediaUserMessageParam{}, profile.NewUnsupportedModalityError("openai", model, profile.ModalityPDF, "document block is empty: missing data, url and file id")
			}
			file := responses.ResponseInputFileContentParam{}
			switch {
			case b.FileID != "":
				file.FileID = openai.String(b.FileID)
			default:
				if b.URL != "" {
					file.FileURL = openai.String(b.URL)
				}
				if len(b.Data) > 0 {
					file.FileData = openai.String(base64.StdEncoding.EncodeToString(b.Data))
				}
			}
			content = append(content, responses.ResponseUserInputContentUnionParam{OfInputFile: &file})
		}
	}
	return responses.ResponseMediaUserMessageParam{
		Content: content,
		Role:    responses.ResponseMediaUserMessageRoleUser,
	}, nil
}

func toResponseMediaInputItems(items []responses.ResponseInputItemUnionParam, media map[int]responses.ResponseMediaUserMessageParam) []responses.ResponseMediaInputItemUnionParam {
	out := make([]responses.ResponseMediaInputItemUnionParam, len(items))
	for i := range items {
		if msg, ok := media[i]; ok {
			msg := msg
			out[i] = responses.ResponseMediaInputItemUnionParam{OfUser: &msg}
			continue
		}
		item := items[i]
		out[i] = responses.ResponseMediaInputItemUnionParam{OfResponseInputItemUnion: &item}
	}
	return out
}
