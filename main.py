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
from whisper_diarizer import Diarizer, WhisperDiarizer, TestDiarizer

current_dir = pathlib.Path(__file__).parent

logger = logging.getLogger(__name__)
load_dotenv()


def encode_audio(data: np.ndarray) -> str:
    """Encode Audio data to send to the server"""
    return base64.b64encode(data.tobytes()).decode("UTF-8")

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
        self.diarizer = TestDiarizer(sample_rate=input_sample_rate)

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
        async for results in self.diarize_stream():
            if results:
                logger.debug(f"DiarizeHandler: got {len(results)} segments")
                # for result in results:
                try:
                    self.output_queue.put_nowait(AdditionalOutputs(results))
                except Exception as e:
                    logger.error(f"DiarizeHandler error queueing: {e}")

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