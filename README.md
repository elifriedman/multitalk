2026-01-18

[[Project Multitalk - Chat]]
# Overview

## Description
Real-time conversation with AI agents that includes speaker diarization, so two people can talk to the agent from the same device.
## Mission
I want to build projects that involve speaking to AI agents. For example:
- a couple's therapist that couples can talk to in real-time, and the AI will know who's who
- an interviewer that can transcribe someone's life stories
## Directions
Use:
- FastRTC to handle audio streaming - [[Project Multitalk - FastRTC]]
- whisperX to handle VAD, transcription, and diarization, handled via [[Project Multitalk - Replicate API]], note we need to handle [[Project Multitalk - Diarization|subtleties]] with the diarization
- Gemini / Claude / OpenAI to handle AI agent response

# Progress
We will build this in an iterative way rather than building all features at once. First, we'll ignore chunking and just get a full pipeline working with input, diarization, AI, TTS working. 
## Tasks
- [ ] 

## General Notes
