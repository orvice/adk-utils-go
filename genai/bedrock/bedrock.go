// Copyright 2025 achetronic
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Package bedrock provides an Amazon Bedrock Converse API based LLM implementation
// for Claude family models running on AWS Bedrock.
package bedrock

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"iter"
	"net/http"
	"sort"
	"strings"

	"github.com/aws/aws-sdk-go-v2/aws"
	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
	bedrockdocument "github.com/aws/aws-sdk-go-v2/service/bedrockruntime/document"
	bedrocktypes "github.com/aws/aws-sdk-go-v2/service/bedrockruntime/types"
	"google.golang.org/adk/model"
	"google.golang.org/genai"
)

var _ model.LLM = (*Model)(nil)

var ErrNoMessageInResponse = errors.New("no message output in Bedrock response")

type converseAPI interface {
	Converse(ctx context.Context, params *bedrockruntime.ConverseInput, optFns ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseOutput, error)
	ConverseStream(ctx context.Context, params *bedrockruntime.ConverseStreamInput, optFns ...func(*bedrockruntime.Options)) (*bedrockruntime.ConverseStreamOutput, error)
}

// HTTPOptions holds optional HTTP-level configuration for AWS SDK loading.
type HTTPOptions struct {
	Client *http.Client
}

// Config holds configuration for creating a Bedrock Claude model.
type Config struct {
	// ModelName is the Bedrock model ID, for example:
	// "anthropic.claude-3-5-sonnet-20241022-v2:0".
	ModelName string
	// Region sets the AWS region. If empty, standard AWS config resolution applies.
	Region string
	// Profile optionally selects a shared config profile.
	Profile string
	// AccessKeyID/SecretAccessKey/SessionToken are optional explicit credentials.
	// If omitted, standard AWS credential resolution applies.
	AccessKeyID     string
	SecretAccessKey string
	// SessionToken is optional when using temporary credentials.
	SessionToken string
	// BaseEndpoint optionally overrides the Bedrock Runtime endpoint.
	BaseEndpoint string
	// MaxOutputTokens sets a default output token cap if req.Config does not override it.
	MaxOutputTokens int
	// AdditionalModelRequestFields passes provider-specific Bedrock fields, useful for
	// Claude-specific features exposed through Converse.
	AdditionalModelRequestFields map[string]any
	// HTTPOptions holds optional HTTP client overrides.
	HTTPOptions HTTPOptions
}

// Model implements model.LLM using Amazon Bedrock's Converse API.
type Model struct {
	client                       converseAPI
	modelName                    string
	maxOutputTokens              int
	additionalModelRequestFields bedrockdocument.Interface
}

// New creates a Bedrock-backed Claude model using standard AWS config resolution.
func New(cfg Config) (*Model, error) {
	loadOpts := make([]func(*awsconfig.LoadOptions) error, 0, 3)

	if cfg.Region != "" {
		loadOpts = append(loadOpts, awsconfig.WithRegion(cfg.Region))
	}
	if cfg.Profile != "" {
		loadOpts = append(loadOpts, awsconfig.WithSharedConfigProfile(cfg.Profile))
	}
	if cfg.AccessKeyID != "" || cfg.SecretAccessKey != "" || cfg.SessionToken != "" {
		loadOpts = append(loadOpts, awsconfig.WithCredentialsProvider(
			credentials.NewStaticCredentialsProvider(cfg.AccessKeyID, cfg.SecretAccessKey, cfg.SessionToken),
		))
	}
	if cfg.HTTPOptions.Client != nil {
		loadOpts = append(loadOpts, awsconfig.WithHTTPClient(cfg.HTTPOptions.Client))
	}

	awsCfg, err := awsconfig.LoadDefaultConfig(context.Background(), loadOpts...)
	if err != nil {
		return nil, fmt.Errorf("load aws config: %w", err)
	}

	client := bedrockruntime.NewFromConfig(awsCfg, func(o *bedrockruntime.Options) {
		if cfg.BaseEndpoint != "" {
			o.BaseEndpoint = aws.String(cfg.BaseEndpoint)
		}
	})

	return newWithClient(client, cfg), nil
}

func newWithClient(client converseAPI, cfg Config) *Model {
	return &Model{
		client:                       client,
		modelName:                    cfg.ModelName,
		maxOutputTokens:              cfg.MaxOutputTokens,
		additionalModelRequestFields: normalizeDocument(cfg.AdditionalModelRequestFields),
	}
}

// Name returns the configured Bedrock model ID.
func (m *Model) Name() string {
	return m.modelName
}

// GenerateContent sends the request to Bedrock Converse/ConverseStream.
func (m *Model) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	if stream {
		return m.generateStream(ctx, req)
	}
	return m.generate(ctx, req)
}

func (m *Model) generate(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildConverseInput(req)
		if err != nil {
			yield(nil, err)
			return
		}

		resp, err := m.client.Converse(ctx, params)
		if err != nil {
			yield(nil, err)
			return
		}

		llmResp, err := m.convertResponse(resp)
		if err != nil {
			yield(nil, err)
			return
		}

		yield(llmResp, nil)
	}
}

func (m *Model) generateStream(ctx context.Context, req *model.LLMRequest) iter.Seq2[*model.LLMResponse, error] {
	return func(yield func(*model.LLMResponse, error) bool) {
		params, err := m.buildConverseStreamInput(req)
		if err != nil {
			yield(nil, err)
			return
		}

		resp, err := m.client.ConverseStream(ctx, params)
		if err != nil {
			yield(nil, err)
			return
		}

		stream := resp.GetStream()
		defer stream.Close() //nolint:errcheck

		builders := map[int]*streamBlockBuilder{}
		var usage *genai.GenerateContentResponseUsageMetadata
		finishReason := genai.FinishReasonUnspecified

		for event := range stream.Events() {
			switch variant := event.(type) {
			case *bedrocktypes.ConverseStreamOutputMemberContentBlockStart:
				start := variant.Value
				index := int(aws.ToInt32(start.ContentBlockIndex))
				builders[index] = newStreamBlockBuilder(start.Start)

			case *bedrocktypes.ConverseStreamOutputMemberContentBlockDelta:
				delta := variant.Value
				index := int(aws.ToInt32(delta.ContentBlockIndex))
				builder := builders[index]
				if builder == nil {
					builder = newStreamBlockBuilder(nil)
					builders[index] = builder
				}

				switch part := delta.Delta.(type) {
				case *bedrocktypes.ContentBlockDeltaMemberText:
					builder.kind = streamBlockKindText
					builder.text.WriteString(part.Value)
					if part.Value != "" {
						if !yield(&model.LLMResponse{
							Content: &genai.Content{
								Role:  genai.RoleModel,
								Parts: []*genai.Part{{Text: part.Value}},
							},
							Partial:      true,
							TurnComplete: false,
						}, nil) {
							return
						}
					}

				case *bedrocktypes.ContentBlockDeltaMemberToolUse:
					builder.kind = streamBlockKindToolUse
					if part.Value.Input != nil {
						builder.toolInput.WriteString(aws.ToString(part.Value.Input))
					}
				}

			case *bedrocktypes.ConverseStreamOutputMemberMessageStop:
				finishReason = convertStopReason(variant.Value.StopReason)

			case *bedrocktypes.ConverseStreamOutputMemberMetadata:
				usage = convertUsageMetadata(variant.Value.Usage)
			}
		}

		if err := stream.Err(); err != nil {
			yield(nil, err)
			return
		}

		content := &genai.Content{Role: genai.RoleModel}
		indexes := make([]int, 0, len(builders))
		for idx := range builders {
			indexes = append(indexes, idx)
		}
		sort.Ints(indexes)
		for _, idx := range indexes {
			if part := builders[idx].toPart(); part != nil {
				content.Parts = append(content.Parts, part)
			}
		}

		yield(&model.LLMResponse{
			Content:       content,
			UsageMetadata: usage,
			FinishReason:  finishReason,
			Partial:       false,
			TurnComplete:  true,
		}, nil)
	}
}

func (m *Model) buildConverseInput(req *model.LLMRequest) (*bedrockruntime.ConverseInput, error) {
	messages, system, toolConfig, inferenceConfig, err := m.buildCommonRequestParts(req)
	if err != nil {
		return nil, err
	}

	input := &bedrockruntime.ConverseInput{
		ModelId:         aws.String(m.modelName),
		Messages:        messages,
		System:          system,
		ToolConfig:      toolConfig,
		InferenceConfig: inferenceConfig,
	}
	if m.additionalModelRequestFields != nil {
		input.AdditionalModelRequestFields = m.additionalModelRequestFields
	}

	return input, nil
}

func (m *Model) buildConverseStreamInput(req *model.LLMRequest) (*bedrockruntime.ConverseStreamInput, error) {
	messages, system, toolConfig, inferenceConfig, err := m.buildCommonRequestParts(req)
	if err != nil {
		return nil, err
	}

	input := &bedrockruntime.ConverseStreamInput{
		ModelId:         aws.String(m.modelName),
		Messages:        messages,
		System:          system,
		ToolConfig:      toolConfig,
		InferenceConfig: inferenceConfig,
	}
	if m.additionalModelRequestFields != nil {
		input.AdditionalModelRequestFields = m.additionalModelRequestFields
	}

	return input, nil
}

func (m *Model) buildCommonRequestParts(req *model.LLMRequest) ([]bedrocktypes.Message, []bedrocktypes.SystemContentBlock, *bedrocktypes.ToolConfiguration, *bedrocktypes.InferenceConfiguration, error) {
	var system []bedrocktypes.SystemContentBlock
	if req.Config != nil && req.Config.SystemInstruction != nil {
		if text := extractTextFromContent(req.Config.SystemInstruction); text != "" {
			system = []bedrocktypes.SystemContentBlock{
				&bedrocktypes.SystemContentBlockMemberText{Value: text},
			}
		}
	}

	messages := make([]bedrocktypes.Message, 0, len(req.Contents))
	for _, content := range req.Contents {
		msg, err := convertContentToMessage(content)
		if err != nil {
			return nil, nil, nil, nil, err
		}
		if msg != nil {
			messages = append(messages, *msg)
		}
	}
	messages = repairMessageHistory(messages)

	var toolConfig *bedrocktypes.ToolConfiguration
	var inferenceConfig *bedrocktypes.InferenceConfiguration
	if req.Config != nil {
		inferenceConfig = buildInferenceConfig(req.Config, m.maxOutputTokens)
		if len(req.Config.Tools) > 0 {
			tools, err := convertTools(req.Config.Tools)
			if err != nil {
				return nil, nil, nil, nil, err
			}
			if len(tools) > 0 {
				toolConfig = &bedrocktypes.ToolConfiguration{Tools: tools}
			}
		}
	} else if m.maxOutputTokens > 0 {
		inferenceConfig = &bedrocktypes.InferenceConfiguration{MaxTokens: aws.Int32(int32(m.maxOutputTokens))}
	}

	return messages, system, toolConfig, inferenceConfig, nil
}

func buildInferenceConfig(cfg *genai.GenerateContentConfig, defaultMaxTokens int) *bedrocktypes.InferenceConfiguration {
	if cfg == nil && defaultMaxTokens <= 0 {
		return nil
	}

	inference := &bedrocktypes.InferenceConfiguration{}
	hasValue := false

	maxTokens := defaultMaxTokens
	if cfg != nil && cfg.MaxOutputTokens > 0 {
		maxTokens = int(cfg.MaxOutputTokens)
	}
	if maxTokens > 0 {
		inference.MaxTokens = aws.Int32(int32(maxTokens))
		hasValue = true
	}

	if cfg != nil {
		if cfg.Temperature != nil {
			inference.Temperature = aws.Float32(*cfg.Temperature)
			hasValue = true
		}
		if cfg.TopP != nil {
			inference.TopP = aws.Float32(*cfg.TopP)
			hasValue = true
		}
		if len(cfg.StopSequences) > 0 {
			inference.StopSequences = append([]string(nil), cfg.StopSequences...)
			hasValue = true
		}
	}

	if !hasValue {
		return nil
	}
	return inference
}

func convertContentToMessage(content *genai.Content) (*bedrocktypes.Message, error) {
	role := convertRole(content.Role)
	blocks := make([]bedrocktypes.ContentBlock, 0, len(content.Parts))

	for _, part := range content.Parts {
		if part.Text != "" {
			blocks = append(blocks, &bedrocktypes.ContentBlockMemberText{Value: part.Text})
		}

		if part.InlineData != nil {
			block, err := convertInlineDataToBlock(part.InlineData)
			if err != nil {
				return nil, err
			}
			blocks = append(blocks, block)
		}

		if part.FunctionCall != nil {
			blocks = append(blocks, &bedrocktypes.ContentBlockMemberToolUse{
				Value: bedrocktypes.ToolUseBlock{
					ToolUseId: aws.String(part.FunctionCall.ID),
					Name:      aws.String(part.FunctionCall.Name),
					Input:     normalizeDocument(part.FunctionCall.Args),
				},
			})
		}

		if part.FunctionResponse != nil {
			blocks = append(blocks, &bedrocktypes.ContentBlockMemberToolResult{
				Value: bedrocktypes.ToolResultBlock{
					ToolUseId: aws.String(part.FunctionResponse.ID),
					Status:    bedrocktypes.ToolResultStatusSuccess,
					Content: []bedrocktypes.ToolResultContentBlock{
						&bedrocktypes.ToolResultContentBlockMemberJson{
							Value: normalizeDocument(part.FunctionResponse.Response),
						},
					},
				},
			})
		}
	}

	if len(blocks) == 0 {
		return nil, nil
	}

	return &bedrocktypes.Message{
		Role:    role,
		Content: blocks,
	}, nil
}

func convertInlineDataToBlock(data *genai.Blob) (bedrocktypes.ContentBlock, error) {
	if data == nil {
		return nil, fmt.Errorf("inline data is nil")
	}

	switch {
	case data.MIMEType == "image/jpeg" || data.MIMEType == "image/jpg":
		return &bedrocktypes.ContentBlockMemberImage{
			Value: bedrocktypes.ImageBlock{
				Format: bedrocktypes.ImageFormatJpeg,
				Source: &bedrocktypes.ImageSourceMemberBytes{Value: data.Data},
			},
		}, nil

	case data.MIMEType == "image/png":
		return &bedrocktypes.ContentBlockMemberImage{
			Value: bedrocktypes.ImageBlock{
				Format: bedrocktypes.ImageFormatPng,
				Source: &bedrocktypes.ImageSourceMemberBytes{Value: data.Data},
			},
		}, nil

	case data.MIMEType == "image/gif":
		return &bedrocktypes.ContentBlockMemberImage{
			Value: bedrocktypes.ImageBlock{
				Format: bedrocktypes.ImageFormatGif,
				Source: &bedrocktypes.ImageSourceMemberBytes{Value: data.Data},
			},
		}, nil

	case data.MIMEType == "image/webp":
		return &bedrocktypes.ContentBlockMemberImage{
			Value: bedrocktypes.ImageBlock{
				Format: bedrocktypes.ImageFormatWebp,
				Source: &bedrocktypes.ImageSourceMemberBytes{Value: data.Data},
			},
		}, nil

	case data.MIMEType == "application/pdf":
		return &bedrocktypes.ContentBlockMemberDocument{
			Value: bedrocktypes.DocumentBlock{
				Name:   aws.String("document"),
				Format: bedrocktypes.DocumentFormatPdf,
				Source: &bedrocktypes.DocumentSourceMemberBytes{Value: data.Data},
			},
		}, nil

	case strings.HasPrefix(data.MIMEType, "text/"):
		return &bedrocktypes.ContentBlockMemberDocument{
			Value: bedrocktypes.DocumentBlock{
				Name:   aws.String("document"),
				Format: bedrocktypes.DocumentFormatTxt,
				Source: &bedrocktypes.DocumentSourceMemberText{Value: string(data.Data)},
			},
		}, nil

	default:
		return nil, fmt.Errorf("unsupported inline data MIME type for Bedrock: %s", data.MIMEType)
	}
}

func convertTools(genaiTools []*genai.Tool) ([]bedrocktypes.Tool, error) {
	tools := make([]bedrocktypes.Tool, 0)

	for _, genaiTool := range genaiTools {
		if genaiTool == nil {
			continue
		}

		for _, decl := range genaiTool.FunctionDeclarations {
			schema := normalizeSchemaDocument(decl.ParametersJsonSchema)
			if schema == nil {
				schema = normalizeSchemaDocument(decl.Parameters)
			}
			if schema == nil {
				schema = map[string]any{
					"type":       "object",
					"properties": map[string]any{},
				}
			}

			tools = append(tools, &bedrocktypes.ToolMemberToolSpec{
				Value: bedrocktypes.ToolSpecification{
					Name:        aws.String(decl.Name),
					Description: aws.String(decl.Description),
					InputSchema: &bedrocktypes.ToolInputSchemaMemberJson{Value: bedrockdocument.NewLazyDocument(schema)},
				},
			})
		}
	}

	return tools, nil
}

func normalizeSchemaDocument(schema any) map[string]any {
	if schema == nil {
		return nil
	}

	var normalized map[string]any
	switch s := schema.(type) {
	case map[string]any:
		normalized = cloneMap(s)
	default:
		data, err := json.Marshal(schema)
		if err != nil {
			return nil
		}
		if err := json.Unmarshal(data, &normalized); err != nil {
			return nil
		}
	}

	if normalized["type"] == nil {
		normalized["type"] = "object"
	}
	if normalized["type"] == "object" && normalized["properties"] == nil {
		normalized["properties"] = map[string]any{}
	}

	return normalized
}

func cloneMap(src map[string]any) map[string]any {
	out := make(map[string]any, len(src))
	for k, v := range src {
		out[k] = v
	}
	return out
}

func (m *Model) convertResponse(resp *bedrockruntime.ConverseOutput) (*model.LLMResponse, error) {
	messageOutput, ok := resp.Output.(*bedrocktypes.ConverseOutputMemberMessage)
	if !ok {
		return nil, ErrNoMessageInResponse
	}

	content := &genai.Content{
		Role:  genai.RoleModel,
		Parts: make([]*genai.Part, 0, len(messageOutput.Value.Content)),
	}

	for _, block := range messageOutput.Value.Content {
		switch variant := block.(type) {
		case *bedrocktypes.ContentBlockMemberText:
			content.Parts = append(content.Parts, &genai.Part{Text: variant.Value})

		case *bedrocktypes.ContentBlockMemberToolUse:
			content.Parts = append(content.Parts, &genai.Part{
				FunctionCall: &genai.FunctionCall{
					ID:   aws.ToString(variant.Value.ToolUseId),
					Name: aws.ToString(variant.Value.Name),
					Args: convertToolInput(variant.Value.Input),
				},
			})
		}
	}

	return &model.LLMResponse{
		Content:       content,
		UsageMetadata: convertUsageMetadata(resp.Usage),
		FinishReason:  convertStopReason(resp.StopReason),
		TurnComplete:  true,
	}, nil
}

func convertUsageMetadata(usage *bedrocktypes.TokenUsage) *genai.GenerateContentResponseUsageMetadata {
	if usage == nil {
		return nil
	}

	return &genai.GenerateContentResponseUsageMetadata{
		PromptTokenCount:     aws.ToInt32(usage.InputTokens),
		CandidatesTokenCount: aws.ToInt32(usage.OutputTokens),
		TotalTokenCount:      aws.ToInt32(usage.TotalTokens),
	}
}

func convertToolInput(input any) map[string]any {
	if input == nil {
		return map[string]any{}
	}
	if m, ok := input.(map[string]any); ok {
		return m
	}
	if doc, ok := input.(interface{ UnmarshalSmithyDocument(any) error }); ok {
		var result map[string]any
		if err := doc.UnmarshalSmithyDocument(&result); err == nil {
			return result
		}
	}

	data, err := json.Marshal(input)
	if err != nil {
		return map[string]any{}
	}

	var result map[string]any
	if err := json.Unmarshal(data, &result); err != nil {
		return map[string]any{}
	}

	return result
}

func normalizeDocument(v any) bedrockdocument.Interface {
	if v == nil {
		return bedrockdocument.NewLazyDocument(map[string]any{})
	}
	if doc, ok := v.(bedrockdocument.Interface); ok {
		return doc
	}
	return bedrockdocument.NewLazyDocument(v)
}

func convertRole(role string) bedrocktypes.ConversationRole {
	switch role {
	case "model":
		return bedrocktypes.ConversationRoleAssistant
	default:
		return bedrocktypes.ConversationRoleUser
	}
}

func convertStopReason(reason bedrocktypes.StopReason) genai.FinishReason {
	switch reason {
	case bedrocktypes.StopReasonEndTurn:
		return genai.FinishReasonStop
	case bedrocktypes.StopReasonToolUse:
		return genai.FinishReasonStop
	case bedrocktypes.StopReasonStopSequence:
		return genai.FinishReasonStop
	case bedrocktypes.StopReasonMaxTokens:
		return genai.FinishReasonMaxTokens
	default:
		return genai.FinishReasonUnspecified
	}
}

func extractTextFromContent(content *genai.Content) string {
	if content == nil {
		return ""
	}
	texts := make([]string, 0, len(content.Parts))
	for _, part := range content.Parts {
		if part.Text != "" {
			texts = append(texts, part.Text)
		}
	}
	return strings.Join(texts, "\n")
}

func repairMessageHistory(messages []bedrocktypes.Message) []bedrocktypes.Message {
	if len(messages) == 0 {
		return messages
	}

	result := make([]bedrocktypes.Message, 0, len(messages))
	for i := 0; i < len(messages); i++ {
		msg := messages[i]
		if msg.Role == bedrocktypes.ConversationRoleAssistant {
			toolUseIDs := extractToolUseIDs(msg)
			if len(toolUseIDs) > 0 {
				if i+1 < len(messages) && messages[i+1].Role == bedrocktypes.ConversationRoleUser {
					matched := map[string]bool{}
					for _, id := range extractToolResultIDs(messages[i+1]) {
						matched[id] = true
					}
					filtered := filterToolUse(msg, matched)
					if len(filtered.Content) > 0 {
						result = append(result, filtered)
					}
					continue
				}

				filtered := filterToolUse(msg, nil)
				if len(filtered.Content) > 0 {
					result = append(result, filtered)
				}
				continue
			}
		}

		result = append(result, msg)
	}

	return result
}

func extractToolUseIDs(msg bedrocktypes.Message) []string {
	ids := make([]string, 0)
	for _, block := range msg.Content {
		if toolUse, ok := block.(*bedrocktypes.ContentBlockMemberToolUse); ok {
			ids = append(ids, aws.ToString(toolUse.Value.ToolUseId))
		}
	}
	return ids
}

func extractToolResultIDs(msg bedrocktypes.Message) []string {
	ids := make([]string, 0)
	for _, block := range msg.Content {
		if toolResult, ok := block.(*bedrocktypes.ContentBlockMemberToolResult); ok {
			ids = append(ids, aws.ToString(toolResult.Value.ToolUseId))
		}
	}
	return ids
}

func filterToolUse(msg bedrocktypes.Message, allowedIDs map[string]bool) bedrocktypes.Message {
	filtered := make([]bedrocktypes.ContentBlock, 0, len(msg.Content))
	for _, block := range msg.Content {
		if toolUse, ok := block.(*bedrocktypes.ContentBlockMemberToolUse); ok {
			if allowedIDs != nil && allowedIDs[aws.ToString(toolUse.Value.ToolUseId)] {
				filtered = append(filtered, block)
			}
			continue
		}
		filtered = append(filtered, block)
	}
	return bedrocktypes.Message{Role: msg.Role, Content: filtered}
}

type streamBlockKind int

const (
	streamBlockKindUnknown streamBlockKind = iota
	streamBlockKindText
	streamBlockKindToolUse
)

type streamBlockBuilder struct {
	kind      streamBlockKind
	toolID    string
	toolName  string
	text      strings.Builder
	toolInput strings.Builder
}

func newStreamBlockBuilder(start bedrocktypes.ContentBlockStart) *streamBlockBuilder {
	builder := &streamBlockBuilder{}
	switch s := start.(type) {
	case *bedrocktypes.ContentBlockStartMemberToolUse:
		builder.kind = streamBlockKindToolUse
		builder.toolID = aws.ToString(s.Value.ToolUseId)
		builder.toolName = aws.ToString(s.Value.Name)
	}
	return builder
}

func (b *streamBlockBuilder) toPart() *genai.Part {
	switch b.kind {
	case streamBlockKindText:
		if b.text.Len() == 0 {
			return nil
		}
		return &genai.Part{Text: b.text.String()}

	case streamBlockKindToolUse:
		args := map[string]any{}
		if text := strings.TrimSpace(b.toolInput.String()); text != "" {
			_ = json.Unmarshal([]byte(text), &args)
		}
		return &genai.Part{
			FunctionCall: &genai.FunctionCall{
				ID:   b.toolID,
				Name: b.toolName,
				Args: args,
			},
		}
	default:
		return nil
	}
}
