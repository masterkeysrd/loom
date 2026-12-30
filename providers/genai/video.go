package loomgenai

import (
	"fmt"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/profile"
	"google.golang.org/genai"
)

const (
	// VideoMetadataKey is the key read from VideoBlock.Extras to attach clip
	// controls to a video sent to Gemini. The value must be a [VideoMetadata]
	// or *[VideoMetadata].
	VideoMetadataKey = "google-genai.video_metadata"

	// MediaResolutionExtensionID is the extension identifier for [MediaResolution].
	MediaResolutionExtensionID = "google-genai.media_resolution"

	maxVideoFPS = 24.0
)

// VideoMetadata configures how Gemini reads a video input.
type VideoMetadata struct {
	// Processing selects how the model processes the video: [genai.MediaProcessingStatic]
	// extracts frames at a fixed rate, [genai.MediaProcessingAgentic] lets the
	// model navigate the video on demand, and [genai.MediaProcessingAuto] lets the
	// server choose automatically based on video duration. When empty, the model
	// default applies.
	Processing genai.MediaProcessing
	// StartOffset skips video before this offset from the start.
	StartOffset time.Duration
	// EndOffset stops reading the video at this offset from the start.
	EndOffset time.Duration
	// FPS sets the frame sampling rate. When nil, Gemini samples at 1 FPS.
	// Valid values are greater than 0 and at most 24.
	FPS *float64
	// ContentLayers selects which layers of the video are returned to the model
	// (frames, audio, transcript). When empty, frames and audio are used.
	ContentLayers []genai.VideoMetadataContentLayer
}

// MediaResolution is an extension that sets the maximum number of tokens
// Gemini allocates per input image or video frame. Lower levels reduce token
// use and latency; higher levels help read fine text or small details.
type MediaResolution struct {
	Level genai.MediaResolution
}

// ExtensionID returns [MediaResolutionExtensionID].
func (MediaResolution) ExtensionID() string { return MediaResolutionExtensionID }

func isYouTubeURL(raw string) bool {
	u, err := url.Parse(strings.TrimSpace(raw))
	if err != nil {
		return false
	}
	host := strings.TrimPrefix(strings.ToLower(u.Hostname()), "www.")
	return host == "youtube.com" || host == "m.youtube.com" || host == "youtu.be"
}

func validateVideoBlock(v *message.VideoBlock) error {
	if v == nil {
		return fmt.Errorf("video block cannot be nil")
	}
	if v.MIMEType == "" && (len(v.Data) > 0 || (v.URL != "" && !isYouTubeURL(v.URL))) {
		return fmt.Errorf("video block requires a MIME type (for example \"video/mp4\") unless it is a YouTube URL")
	}
	return nil
}

func videoOptionsFromExtras(extras map[string]any) (*VideoMetadata, error) {
	var vm *VideoMetadata
	switch v := extras[VideoMetadataKey].(type) {
	case nil:
		return nil, nil
	case VideoMetadata:
		vm = &v
	case *VideoMetadata:
		vm = v
	default:
		return nil, fmt.Errorf("video block extra %q must be a VideoMetadata, got %T", VideoMetadataKey, v)
	}
	if vm == nil {
		return nil, nil
	}
	if vm.StartOffset < 0 || vm.EndOffset < 0 {
		return nil, fmt.Errorf("video metadata offsets must not be negative")
	}
	if vm.EndOffset > 0 && vm.EndOffset <= vm.StartOffset {
		return nil, fmt.Errorf("video metadata end offset (%s) must be after start offset (%s)", vm.EndOffset, vm.StartOffset)
	}
	if vm.FPS != nil && (*vm.FPS <= 0 || *vm.FPS > maxVideoFPS) {
		return nil, fmt.Errorf("video metadata fps must be greater than 0 and at most %v, got %v", maxVideoFPS, *vm.FPS)
	}
	return vm, nil
}

func videoBlockToPart(v *message.VideoBlock) (*genai.Part, error) {
	if err := validateVideoBlock(v); err != nil {
		return nil, err
	}
	part, err := mediaBlockToPart(profile.ModalityVideo, v.Data, v.URL, v.MIMEType)
	if err != nil {
		return nil, err
	}
	vm, err := videoOptionsFromExtras(v.Extras)
	if err != nil {
		return nil, err
	}
	if vm == nil {
		return part, nil
	}
	part.MediaProcessing = vm.Processing
	if vm.StartOffset != 0 || vm.EndOffset != 0 || vm.FPS != nil || len(vm.ContentLayers) > 0 {
		md := &genai.VideoMetadata{
			StartOffset:   vm.StartOffset,
			EndOffset:     vm.EndOffset,
			ContentLayers: slices.Clone(vm.ContentLayers),
		}
		if vm.FPS != nil {
			md.FPS = new(*vm.FPS)
		}
		part.VideoMetadata = md
	}
	return part, nil
}
