"""HTTP and WebSocket server for RocketLand (reset, step, state, schema, ws).

uvicorn server.app:app --host 0.0.0.0 --port 8000
"""

from openenv.core.env_server.http_server import create_app

try:
    from ..models import RocketAction, RocketObservation
    from .rocketland_environment import RocketLandEnvironment
except ImportError:
    from models import RocketAction, RocketObservation
    from server.rocketland_environment import RocketLandEnvironment

app = create_app(
    RocketLandEnvironment,
    RocketAction,
    RocketObservation,
    env_name="rocketland",
    max_concurrent_envs=16,  # every session flies its own rocket
)


def main(host: str = "0.0.0.0", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    main(port=ap.parse_args().port)
