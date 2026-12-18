package loomantigravity

import (
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/masterkeysrd/loom/llm"
	"github.com/masterkeysrd/loom/message"
	"github.com/masterkeysrd/loom/providers/antigravity/sdk"
)

const (
	// VideoMetadataKey is the key read from VideoBlock.Extras to attach clip
	// controls to a video sent to Gemini models. The value must be a
	// [VideoMetadata] or *[VideoMetadata].
	VideoMetadataKey = "antigravity.video_metadata"

	// MediaResolutionExtensionID is the unique identifier for the MediaResolution extension.
	MediaResolutionExtensionID = "antigravity.media_resolution"

	maxVideoFPS = 24.0
)

// Supported [MediaResolution] levels.
const (
	MediaResolutionLow    = "MEDIA_RESOLUTION_LOW"
	MediaResolutionMedium = "MEDIA_RESOLUTION_MEDIUM"
	MediaResolutionHigh   = "MEDIA_RESOLUTION_HIGH"
)

// VideoMetadata configures how Gemini reads a video input.
type VideoMetadata struct {
	// StartOffset skips video before this offset from the start.
	StartOffset time.Duration
	// EndOffset stops reading the video at this offset from the start.
	EndOffset time.Duration
	// FPS sets the frame sampling rate. When nil, the model default applies.
	// Valid values are greater than 0 and at most 24.
	FPS *float64
}

// MediaResolution is an extension that sets the maximum number of tokens
// allocated per input image or video frame. Level must be one of
// [MediaResolutionLow], [MediaResolutionMedium] or [MediaResolutionHigh].
type MediaResolution struct {
	Level string
}

// ExtensionID returns MediaResolutionExtensionID.
func (MediaResolution) ExtensionID() string { return MediaResolutionExtensionID }

func extractMediaResolution(req *llm.Request) (string, bool, error) {
	if req == nil || req.Extensions == nil {
		return "", false, nil
	}
	ext, ok := req.Extensions[MediaResolutionExtensionID]
	if !ok || ext == nil {
		return "", false, nil
	}
	var level string
	switch v := ext.(type) {
	case MediaResolution:
		level = v.Level
	case *MediaResolution:
		if v == nil {
			return "", false, nil
		}
		level = v.Level
	default:
		return "", false, fmt.Errorf("extension %q must be a MediaResolution, got %T", MediaResolutionExtensionID, ext)
	}
	switch level {
	case "":
		return "", false, nil
	case MediaResolutionLow, MediaResolutionMedium, MediaResolutionHigh:
		return level, true, nil
	default:
		return "", false, fmt.Errorf("unsupported media resolution %q", level)
	}
}

func formatJSONDuration(d time.Duration) string {
	secs := d / time.Second
	nanos := d % time.Second
	if nanos == 0 {
		return strconv.FormatInt(int64(secs), 10) + "s"
	}
	frac := strings.TrimRight(fmt.Sprintf("%09d", int64(nanos)), "0")
	return strconv.FormatInt(int64(secs), 10) + "." + frac + "s"
}

func videoMetadataFromExtras(extras map[string]any) (*sdk.VideoMetadata, error) {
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
	if vm.StartOffset == 0 && vm.EndOffset == 0 && vm.FPS == nil {
		return nil, nil
	}
	out := &sdk.VideoMetadata{}
	if vm.StartOffset > 0 {
		out.StartOffset = formatJSONDuration(vm.StartOffset)
	}
	if vm.EndOffset > 0 {
		out.EndOffset = formatJSONDuration(vm.EndOffset)
	}
	if vm.FPS != nil {
		out.FPS = new(*vm.FPS)
	}
	return out, nil
}

func applyVideoMetadata(part *sdk.Part, v *message.VideoBlock) error {
	md, err := videoMetadataFromExtras(v.Extras)
	if err != nil {
		return err
	}
	part.VideoMetadata = md
	return nil
}
