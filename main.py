import time
from dataclasses import asdict
from speechmatics.rt import ClientMessageType
import asyncio
import base64
import json
import os
import pathlib
import logging
from typing import AsyncGenerator, Literal

import gradio as gr
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from fastrtc import (
    ReplyOnPause,
    AdditionalOutputs,
    AsyncStreamHandler,
    Stream,
    get_cloudflare_turn_credentials_async,
    wait_for_item,
)
from gradio.utils import get_space
from pydantic import BaseModel

from speechmatics.rt import (
    AsyncClient,
    ConversationConfig,
    ServerMessageType,
    SpeakerDiarizationConfig,
    TranscriptionConfig,
    TranscriptResult,
    OperatingPoint,
    AudioFormat,
    AudioEncoding,
    SpeakerIdentifier,
    AuthenticationError,
)


current_dir = pathlib.Path(__file__).parent

logger = logging.getLogger(__name__)
load_dotenv()


def encode_audio(data: np.ndarray) -> str:
    """Encode Audio data to send to the server"""
    return base64.b64encode(data.tobytes()).decode("UTF-8")

def encode_to_pcm(data: np.ndarray, format: AudioEncoding):
    """Encode Audio data to PCM format"""
    if format == AudioEncoding.PCM_S16LE:
        return data.astype(np.int16).tobytes()
    elif format == AudioEncoding.PCM_F32LE:
        return data.astype(np.float32).tobytes()
    else:
        raise ValueError(f"Unsupported format: {format} ")

def decode_audio(data: str) -> np.ndarray:
    """Decode Audio data received from the server"""
    return np.frombuffer(base64.b64decode(data), dtype=np.int16)



class DiarizeHandler(AsyncStreamHandler):
    """Handler for the Gemini API"""
    def __init__(
        self,
        expected_layout: Literal["mono"] = "mono",
        output_sample_rate: int = 16000,
    ) -> None:
        input_sample_rate = 16000
        super().__init__(
            expected_layout,
            output_sample_rate,
            input_sample_rate=input_sample_rate,
        )
        self.pause_detector = ReplyOnPause(lambda: None, input_sample_rate=input_sample_rate, output_sample_rate=output_sample_rate)
        self.input_queue: asyncio.Queue = asyncio.Queue()
        self.output_queue: asyncio.Queue = asyncio.Queue()
        self.quit: asyncio.Event = asyncio.Event()
        if os.path.exists(".cache/speakers.json"):
            with open(".cache/speakers.json", "r") as f:
                self.speaker_ids = [SpeakerIdentifier(**s) for s in json.load(f)]
        else:
            self.speaker_ids = []
        self.input_hash = set()
        self.UPDATE_SPEAKERS_INTERVAL = 10
        self.last_checked = 0

    def check_for_pause(self, frame: tuple[int, np.ndarray]) -> None:
        if self.pause_detector.state.responding and not self.pause_detector.can_interrupt:
            return False
        self.pause_detector.process_audio(frame, self.pause_detector.state)
        if self.pause_detector.state.pause_detected:
            self.pause_detector.reset()
            return True
        return False

    def copy(self) -> "DiarizeHandler":
        return DiarizeHandler(
            expected_layout="mono",
            output_sample_rate=self.output_sample_rate,
        )

    async def start_up(self):
        logger.info("DiarizeHandler: start_up called")

        audio_format = AudioFormat(
            encoding=AudioEncoding.PCM_S16LE,
            chunk_size=4096,
            sample_rate=16000,
        )

        # Configure transcription with partials enabled
        logger.info(f"DiarizeHandler: start_up called with {len(self.speaker_ids)} speakers: {self.speaker_ids}")
        transcription_config = TranscriptionConfig(
            language="en",
            enable_partials=False,
            operating_point=OperatingPoint.ENHANCED,
            diarization="speaker",
            speaker_diarization_config=SpeakerDiarizationConfig(
                max_speakers=10,
                speakers=self.speaker_ids
            ),
            conversation_config=ConversationConfig(
                end_of_utterance_silence_trigger=0.2
            )
        )
        self.transcript = []
        new_transcripts = []
        async with AsyncClient(api_key=os.getenv("SPEECHMATICS_API_KEY")) as client:

            @client.on(ServerMessageType.ADD_TRANSCRIPT)
            def handle_final_transcript(message):
                transcript_result = TranscriptResult.from_message(message)
                sentence = []
                speakers = []
                timing = []
                for result in transcript_result.results:
                    if not result.alternatives:
                        continue
                    max_alternative = max(result.alternatives, key=lambda x: x.confidence)
                    word = max_alternative.content
                    speaker = max_alternative.speaker
                    if result.attaches_to == "previous" and len(sentence) > 0:
                        sentence[-1] = f"{sentence[-1]}{word}"
                    else:
                        sentence.append(word)
                        speakers.append(speaker)
                        timing.append((result.start_time, result.end_time))
                    if result.is_eos:
                        most_common_speaker = max(set(speakers), key=speakers.count)
                        start_time = min(t[0] for t in timing)
                        end_time = max(t[1] for t in timing)
                        full_sentence = " ".join(sentence)
                        new_transcripts.append({"role": most_common_speaker, "content": full_sentence, "start": start_time, "end": end_time})
                        sentence.clear()
                        speakers.clear()
                        timing.clear()
                if len(sentence) > 0:
                    most_common_speaker = max(set(speakers), key=speakers.count)
                    start_time = min(t[0] for t in timing)
                    end_time = max(t[1] for t in timing)
                    full_sentence = " ".join(sentence)
                    new_transcripts.append({"role": most_common_speaker, "content": full_sentence, "start": start_time, "end": end_time})

                logger.info(f"SPEECHMATICS [final]: {transcript_result.metadata.transcript}")

            # Handle partial transcripts (interim results)
            @client.on(ServerMessageType.ADD_PARTIAL_TRANSCRIPT)
            def handle_partial_transcript(message):
                result = TranscriptResult.from_message(message)
                transcript = result.metadata.transcript
                if transcript:
                    logger.info(f"SPEECHMATICS [partial]: {result}")
            
            @client.on(ServerMessageType.SPEAKERS_RESULT)
            def handle_speaker_enrollemnt(message):
                current_labels = [s.label for s in self.speaker_ids]
                for speaker in message.get("speakers", []):
                    label = speaker.get("label")
                    identifiers = speaker.get("speaker_identifiers", [])

                    # check if identifiers already in speaker_ids
                    if label in current_labels:
                        speaker = [s for s in self.speaker_ids if s.label == label][0]
                        if sorted(speaker.speaker_identifiers) != sorted(identifiers):
                            speaker.speaker_identifiers = sorted(set(speaker.speaker_identifiers + identifiers))
                        continue

                    if label and identifiers:
                        self.speaker_ids.append(
                            SpeakerIdentifier(
                                label=label,
                                speaker_identifiers=identifiers,
                            )
                        )
                with open(".cache/speakers.json", "w") as f:
                    s = [asdict(s) for s in self.speaker_ids]
                    for speaker in s:
                        # check if the label format is S1, S2, ...
                        if speaker["label"].startswith("S") and speaker["label"][1:].isdigit():
                            speaker["label"] = f"Speaker {speaker['label']}"
                    json.dump(s, f, indent=2, sort_keys=True)

                logger.info(f"SPEECHMATICS Enrolling Speakers: {[s.label for s in self.speaker_ids]}")

            @client.on(ServerMessageType.END_OF_UTTERANCE)
            def handle_end_of_utterance(message):
                combined_transcript = []
                for i in range(len(new_transcripts)):
                    if i == 0:
                        combined_transcript.append(new_transcripts[i])
                    else:
                        if new_transcripts[i]["role"] == combined_transcript[-1]["role"]:
                            combined_transcript[-1]["content"] += " " + new_transcripts[i]["content"]
                            combined_transcript[-1]["end"] = new_transcripts[i]["end"]
                        else:
                            combined_transcript.append(new_transcripts[i])
                logger.info(f"SPEECHMATICS END OF UTTERANCE: {combined_transcript}")
                self.output_queue.put_nowait(AdditionalOutputs(combined_transcript))
                self.transcript.extend(combined_transcript)
                new_transcripts.clear()



            # Start transcription session
            await client.start_session(
                transcription_config=transcription_config,
                audio_format=audio_format,
            )


            sent_already = set()
            while not self.quit.is_set():
                try:
                    frame = await asyncio.wait_for(self.input_queue.get(), 0.1)
                    sample_rate, array = frame
                    array = array.squeeze()
                    # hash array content
                    logger.debug(f"DiarizeHandler: received frame duration={len(array)/sample_rate}s, shape={array.shape}, dtype={array.dtype}, max={array.max() if array.size > 0 else 'N/A'}")
                    array_hash = hash(array.tobytes())
                    if array_hash in sent_already:
                        logger.error("ERROR Trying to transcribe the same clip again")
                        continue
                    sent_already.add(array_hash)
                    await client.send_audio(encode_to_pcm(array, audio_format.encoding))


                    current_labels = list(set([s['role'] for s in self.transcript]))
                    new_labels = [lbl for lbl in current_labels if all(lbl != s.label for s in self.speaker_ids)]
                    if new_labels and time.time() - self.last_checked > self.UPDATE_SPEAKERS_INTERVAL:
                        self.last_checked = time.time()
                        await client.send_message({"message": ClientMessageType.GET_SPEAKERS})

                except (asyncio.TimeoutError, TimeoutError):
                    pass

    async def diarize_stream(self) -> AsyncGenerator[list[dict], None]:
        logger.info("DiarizeHandler: diarize_stream generator started")
        while not self.quit.is_set():
            try:
                frame = await asyncio.wait_for(self.input_queue.get(), 0.1)
                sample_rate, array = frame
                array = array.squeeze()
                logger.debug(f"DiarizeHandler: received frame shape={array.shape}, dtype={array.dtype}, max={array.max() if array.size > 0 else 'N/A'}")
                speaking_paused = self.check_for_pause(frame)
                results = await self.diarizer.process(array, detected_pause=speaking_paused)
                if results:
                    yield results
                    
            except (asyncio.TimeoutError, TimeoutError):
                pass
            except Exception as e:
                logger.exception("DiarizeHandler input queue error", exc_info=e)

    async def receive(self, frame: tuple[int, np.ndarray]) -> None:
        array_hash = hash(frame[1].tobytes())
        if array_hash in self.input_hash:
            logger.error("ERROR Trying to queue the same clip again")
            return
        self.input_hash.add(array_hash)
        self.input_queue.put_nowait(frame)

    async def emit(self) -> tuple[int, np.ndarray] | None:
        return await wait_for_item(self.output_queue)

    def shutdown(self) -> None:
        self.quit.set()


def update_chatbot(chatbot: list[dict], response: dict | list[dict]):
    if isinstance(response, list):
        for item in response:
            # Map Speaker labels to user/assistant or keep if component handles it
            # For gr.Chatbot messages, we'll keep the speaker label as the name but role as user
            role = "user" if item.get("role") != "silence" else "assistant"
            chatbot.append({"role": role, "content": f"**{item.get('role')}**: {item.get('content')}" if item.get('content') else f"*{item.get('role')}*"})
    else:
        chatbot.append(response)
    return chatbot

chatbot = gr.Chatbot(type="messages", allow_tags=True)

stream = Stream(
    modality="audio",
    mode="send-receive",
    handler=DiarizeHandler(),
    additional_inputs=[chatbot],
    additional_outputs=[chatbot],
    additional_outputs_handler=update_chatbot,
    rtc_configuration=get_cloudflare_turn_credentials_async if get_space() else None,
    concurrency_limit=5 if get_space() else None,
    time_limit=90 if get_space() else None,
)


class InputData(BaseModel):
    webrtc_id: str


app = FastAPI()

stream.mount(app)


@app.post("/input_hook")
async def _(body: InputData):
    stream.set_input(body.webrtc_id)
    return {"status": "ok"}

@app.get("/outputs")
def _(webrtc_id: str):
    async def output_stream():
        import json

        async for output in stream.output_stream(webrtc_id):
            s = json.dumps(output.args[0])
            yield f"event: output\ndata: {s}\n\n"

    return StreamingResponse(output_stream(), media_type="text/event-stream")

@app.get("/")
async def index():
    rtc_config = await get_cloudflare_turn_credentials_async() if get_space() else None
    html_content = (current_dir / "index.html").read_text()
    html_content = html_content.replace("__RTC_CONFIGURATION__", json.dumps(rtc_config))
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    import os
    logging.basicConfig(format='%(asctime)s-%(levelname)s-%(filename)s:%(lineno)d - %(message)s', level=logging.INFO)

    if (mode := os.getenv("MODE")) == "UI":
        stream.ui.launch(server_port=7860)
    elif mode == "PHONE":
        stream.fastphone(host="0.0.0.0", port=7860)
    else:
        import uvicorn

        uvicorn.run(app, host="0.0.0.0", port=7860)