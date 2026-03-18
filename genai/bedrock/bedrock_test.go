package bedrock

import (
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	bedrockdocument "github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	bedrocktypes "github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

func TestBuildConverseInput_ConvertsMessagesSystemAndTools(t *testing.T) {
	m := newWithClient(nil, Config{
		ModelName:       "anthropic.claude-3-5-sonnet-20241022-v2:0",
		MaxOutputTokens: 2048,
		AdditionalModelRequestFields: map[string]any{
			"anthropic_version": "bedrock-2023-05-31",
		},
	})

	temp := float32(0.2)
	topP := float32(0.9)
	req := &genai.GenerateContentConfig{
		SystemInstruction: &genai.Content{Parts: []*genai.Part{{Text: "system prompt"}}},
		Temperature:       &temp,
		TopP:              &topP,
		StopSequences:     []string{"STOP"},
		Tools: []*genai.Tool{{
			FunctionDeclarations: []*genai.FunctionDeclaration{{
				Name:        "lookup_weather",
				Description: "Look up weather",
				ParametersJsonSchema: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"city": map[string]any{"type": "string"},
					},
					"required": []string{"city"},
				},
			}},
		}},
	}

	reqWrapper := &modelRequest{
		Config: req,
		Contents: []*genai.Content{
			{Role: "user", Parts: []*genai.Part{{Text: "hi"}}},
			{Role: "model", Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
				ID:   "tool-1",
				Name: "lookup_weather",
				Args: map[string]any{"city": "Shanghai"},
			}}}},
			{Role: "user", Parts: []*genai.Part{{FunctionResponse: &genai.FunctionResponse{
				ID:       "tool-1",
				Name:     "lookup_weather",
				Response: map[string]any{"weather": "sunny"},
			}}}},
		},
	}

	input, err := m.buildConverseInput(reqWrapper.toLLMRequest())
	if err != nil {
		t.Fatalf("buildConverseInput() error = %v", err)
	}

	if got := aws.ToString(input.ModelId); got != "anthropic.claude-3-5-sonnet-20241022-v2:0" {
		t.Fatalf("ModelId = %q, want configured model", got)
	}
	if input.InferenceConfig == nil || aws.ToInt32(input.InferenceConfig.MaxTokens) != 2048 {
		t.Fatalf("MaxTokens not applied: %#v", input.InferenceConfig)
	}
	if input.InferenceConfig == nil || aws.ToFloat32(input.InferenceConfig.Temperature) != temp {
		t.Fatalf("Temperature = %#v, want %v", input.InferenceConfig, temp)
	}
	if len(input.System) != 1 {
		t.Fatalf("System blocks = %d, want 1", len(input.System))
	}
	if text, ok := input.System[0].(*bedrocktypes.SystemContentBlockMemberText); !ok || text.Value != "system prompt" {
		t.Fatalf("System block = %#v, want text block", input.System[0])
	}
	if len(input.Messages) != 3 {
		t.Fatalf("Messages = %d, want 3", len(input.Messages))
	}
	if input.ToolConfig == nil || len(input.ToolConfig.Tools) != 1 {
		t.Fatalf("ToolConfig = %#v, want 1 tool", input.ToolConfig)
	}
	if input.AdditionalModelRequestFields == nil {
		t.Fatal("AdditionalModelRequestFields = nil, want configured value")
	}
}

func TestConvertResponse_ConvertsTextAndToolUse(t *testing.T) {
	m := newWithClient(nil, Config{ModelName: "anthropic.claude-3-5-sonnet-20241022-v2:0"})

	resp, err := m.convertResponse(&bedrockruntime.ConverseOutput{
		Output: &bedrocktypes.ConverseOutputMemberMessage{
			Value: bedrocktypes.Message{
				Role: bedrocktypes.ConversationRoleAssistant,
				Content: []bedrocktypes.ContentBlock{
					&bedrocktypes.ContentBlockMemberText{Value: "Let me check."},
					&bedrocktypes.ContentBlockMemberToolUse{
						Value: bedrocktypes.ToolUseBlock{
							ToolUseId: aws.String("tool-123"),
							Name:      aws.String("lookup_weather"),
							Input:     bedrockdocument.NewLazyDocument(map[string]any{"city": "Hangzhou"}),
						},
					},
				},
			},
		},
		StopReason: bedrocktypes.StopReasonToolUse,
		Usage: &bedrocktypes.TokenUsage{
			InputTokens:  aws.Int32(10),
			OutputTokens: aws.Int32(5),
			TotalTokens:  aws.Int32(15),
		},
	})
	if err != nil {
		t.Fatalf("convertResponse() error = %v", err)
	}

	if len(resp.Content.Parts) != 2 {
		t.Fatalf("Parts = %d, want 2", len(resp.Content.Parts))
	}
	if resp.Content.Parts[0].Text != "Let me check." {
		t.Fatalf("text part = %#v", resp.Content.Parts[0])
	}
	if resp.Content.Parts[1].FunctionCall == nil {
		t.Fatalf("tool part = %#v, want function call", resp.Content.Parts[1])
	}
	if resp.Content.Parts[1].FunctionCall.Name != "lookup_weather" {
		t.Fatalf("tool name = %q", resp.Content.Parts[1].FunctionCall.Name)
	}
	if resp.UsageMetadata == nil || resp.UsageMetadata.TotalTokenCount != 15 {
		t.Fatalf("usage = %#v, want total tokens", resp.UsageMetadata)
	}
	if resp.FinishReason != genai.FinishReasonStop {
		t.Fatalf("FinishReason = %v, want stop", resp.FinishReason)
	}
}

func TestRepairMessageHistory_RemovesOrphanToolUse(t *testing.T) {
	messages := []bedrocktypes.Message{
		{
			Role: bedrocktypes.ConversationRoleAssistant,
			Content: []bedrocktypes.ContentBlock{
				&bedrocktypes.ContentBlockMemberText{Value: "checking"},
				&bedrocktypes.ContentBlockMemberToolUse{
					Value: bedrocktypes.ToolUseBlock{
						ToolUseId: aws.String("orphan"),
						Name:      aws.String("lookup"),
						Input:     bedrockdocument.NewLazyDocument(map[string]any{}),
					},
				},
			},
		},
	}

	repaired := repairMessageHistory(messages)
	if len(repaired) != 1 {
		t.Fatalf("repaired messages = %d, want 1", len(repaired))
	}
	if len(repaired[0].Content) != 1 {
		t.Fatalf("repaired content len = %d, want 1", len(repaired[0].Content))
	}
	if _, ok := repaired[0].Content[0].(*bedrocktypes.ContentBlockMemberText); !ok {
		t.Fatalf("remaining content = %#v, want text block", repaired[0].Content[0])
	}
}

type modelRequest struct {
	Config   *genai.GenerateContentConfig
	Contents []*genai.Content
}

func (r *modelRequest) toLLMRequest() *model.LLMRequest {
	return &model.LLMRequest{
		Model:    "test-model",
		Config:   r.Config,
		Contents: r.Contents,
	}
}
