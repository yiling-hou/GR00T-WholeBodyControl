from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import tyro

from decoupled_wbc.control.main.constants import STATE_TOPIC_NAME
from decoupled_wbc.control.utils.ros_utils import ROSManager, ROSMsgSubscriber


@dataclass
class RecordFloatingBaseVelConfig:
    output_path: str = "outputs/floating_base_vel.npy"
    """Path to the saved velocity array."""

    timestamps_output_path: str = "outputs/floating_base_vel_timestamps.npy"
    """Path to the saved receive timestamps."""

    topic_name: str = STATE_TOPIC_NAME
    """ROS topic carrying the packed observation dict."""

    duration_sec: float | None = None
    """Optional recording duration. If unset, record until Ctrl+C."""

    max_samples: int | None = None
    """Optional maximum number of samples to record."""

    poll_interval_sec: float = 0.001
    """Polling interval while waiting for the next message."""


def main(config: RecordFloatingBaseVelConfig):
    ros_manager = ROSManager(node_name="floating_base_vel_recorder")
    subscriber = ROSMsgSubscriber(config.topic_name)

    output_path = Path(config.output_path)
    timestamps_output_path = Path(config.timestamps_output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamps_output_path.parent.mkdir(parents=True, exist_ok=True)

    velocities: list[np.ndarray] = []
    receive_timestamps: list[float] = []

    start_time = time.monotonic()
    print(f"Subscribing to {config.topic_name}")
    print("Waiting for observations. Press Ctrl+C to stop.")

    try:
        while ros_manager.ok():
            msg = subscriber.get_msg()
            if msg is None:
                time.sleep(config.poll_interval_sec)
                continue

            if "floating_base_vel" not in msg:
                continue

            velocities.append(np.asarray(msg["floating_base_vel"], dtype=np.float64).copy())

            if "timestamps" in msg and isinstance(msg["timestamps"], dict):
                receive_timestamps.append(float(msg["timestamps"].get("proprio", time.time())))
            else:
                receive_timestamps.append(time.time())

            if config.max_samples is not None and len(velocities) >= config.max_samples:
                break

            if config.duration_sec is not None and (time.monotonic() - start_time) >= config.duration_sec:
                break
    except ros_manager.exceptions():
        pass
    finally:
        velocities_array = np.asarray(velocities, dtype=np.float64)
        timestamps_array = np.asarray(receive_timestamps, dtype=np.float64)

        np.save(output_path, velocities_array)
        np.save(timestamps_output_path, timestamps_array)

        if len(timestamps_array) >= 2:
            dt = np.diff(timestamps_array)
            print(
                f"Saved {len(velocities_array)} samples to {output_path}. "
                f"Median dt: {np.median(dt):.6f}s, mean dt: {np.mean(dt):.6f}s"
            )
        else:
            print(f"Saved {len(velocities_array)} samples to {output_path}.")

        print(f"Saved timestamps to {timestamps_output_path}.")
        ros_manager.shutdown()


if __name__ == "__main__":
    config = tyro.cli(RecordFloatingBaseVelConfig)
    main(config)
