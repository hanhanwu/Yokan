"""Local OpenEnv server. Fault selection belongs to the experiment harness."""

import argparse

from openenv.core.env_server.http_server import create_app
import uvicorn

from ..application import FAULTS, SCENARIO_VARIANTS
from .environment import ServiceDeskEnvironment
from .models import InvestigationAction, InvestigationObservation, InvestigationReset, InvestigationState


def make_app(budget=24, fault=None, variant="standard"):
    return create_app(lambda: ServiceDeskEnvironment(budget=budget, fault=fault, variant=variant),
                      InvestigationAction, InvestigationObservation,
                      state_cls=InvestigationState, reset_cls=InvestigationReset,
                      env_name="service_desk_investigation", max_concurrent_envs=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--budget", type=int, default=24)
    parser.add_argument("--fault", choices=[*FAULTS, "healthy"])
    parser.add_argument("--variant", choices=SCENARIO_VARIANTS, default="standard")
    args = parser.parse_args()
    uvicorn.run(make_app(args.budget, args.fault, args.variant), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
