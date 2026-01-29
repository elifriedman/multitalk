2026-01-18

[[Project Multitalk - Chat]]
# Overview

## Description
Real-time conversation with AI agents that includes speaker diarization, so two people can talk to the agent from the same device.
## Mission
I want to build projects that involve speaking to AI agents. For example:
- a couple's therapist that couples can talk to in real-time, and the AI will know who's who
- an interviewer that can transcribe someone's life stories
## Design
### Infrastructure
There are a few options for audio streaming: 
- LiveKit
- PipeCat
- FastRTC
	- I'm using this because it seems easy to set up
	- [[Project Multitalk - FastRTC]]

### Speech to Text / Diarization
- whisperX to handle VAD, transcription, and diarization, handled via [[Project Multitalk - Replicate API]], note we need to handle [[Project Multitalk - Diarization|subtleties]] with the diarization

### AI model
- Gemini / Claude / OpenAI to handle AI agent response

### Text to Speech
- the AI model could output audio
- a dedicated model

# Metrics
- Latency 
	- how long between finishing to speak and hearing the AI's response? 
	- can be broken down into: 
		- Latency for STT+diarization 
		- Latency for AI model
		- Latency for TTS
- speaker accuracy
	- how accurately can it detect speakers 
		- within chunk
		- across chunks
- AI usefulness
	- measuring the prompts / context engineering to see whether it does the task well

# Progress
We will build this in an iterative way rather than building all features at once. First, we'll ignore chunking and just get a full pipeline working with input, diarization, AI, TTS working. 

## 2026-01-28
I tried whisperX diarization. It uses 30 second chunks, so if someone speaks for less than 30 seconds, it could degrade results. We should really build comprehensive testing to make sure it works

## Tasks
- [ ] 

## General Notes
