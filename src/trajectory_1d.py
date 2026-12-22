"""1D vertical rocket trajectory simulator (ascent to apogee)."""

from dataclasses import dataclass
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class RocketConfig:
    dry_mass_kg: float = 0.45
    propellant_mass_kg: float = 0.06
    avg_thrust_n: float = 22.0
    burn_time_s: float = 1.2
    drag_coeff: float = 0.75
    diameter_m: float = 0.066
    air_density_kg_m3: float = 1.225
    gravity_m_s2: float = 9.80665

    @property
    def cross_section_area_m2(self) -> float:
        radius = self.diameter_m / 2.0
        return float(np.pi * radius**2)


def simulate_ascent(cfg: RocketConfig, dt: float = 0.005) -> dict[str, np.ndarray | float]:
    area = cfg.cross_section_area_m2
    t = 0.0
    h = 0.0
    v = 0.0

    t_list = [t]
    h_list = [h]
    v_list = [v]
    a_list = [0.0]

    while True:
        t_next = t + dt
        if t < cfg.burn_time_s:
            burn_frac = min(t_next, cfg.burn_time_s) / cfg.burn_time_s
            mass = cfg.dry_mass_kg + cfg.propellant_mass_kg * (1.0 - burn_frac)
            f_thrust = cfg.avg_thrust_n
        else:
            mass = cfg.dry_mass_kg
            f_thrust = 0.0

        f_drag = 0.5 * cfg.air_density_kg_m3 * cfg.drag_coeff * area * v * abs(v)
        f_net = f_thrust - mass * cfg.gravity_m_s2 - f_drag
        accel = f_net / mass

        v_next = v + accel * dt
        h_next = max(0.0, h + 0.5 * (v + v_next) * dt)

        t_list.append(t_next)
        h_list.append(h_next)
        v_list.append(v_next)
        a_list.append(accel)

        t, h, v = t_next, h_next, v_next
        if t > cfg.burn_time_s and v_next <= 0.0:
            break

    t_arr = np.array(t_list)
    h_arr = np.array(h_list)
    v_arr = np.array(v_list)
    a_arr = np.array(a_list)
    apogee_idx = int(np.argmax(h_arr))

    return {
        "t": t_arr,
        "altitude_m": h_arr,
        "velocity_m_s": v_arr,
        "accel_m_s2": a_arr,
        "apogee_m": float(h_arr[apogee_idx]),
        "apogee_ft": float(h_arr[apogee_idx] * 3.28084),
        "t_apogee_s": float(t_arr[apogee_idx]),
        "max_velocity_m_s": float(np.max(v_arr)),
    }


def plot_flight_profile(results: dict[str, np.ndarray | float], save_path: str | None = None) -> None:
    t = results["t"]
    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)

    axes[0].plot(t, results["altitude_m"], color="#1B2A4A", linewidth=2)
    axes[0].set_ylabel("Altitude (m)")
    axes[0].set_title("1D Vertical Rocket Ascent Profile")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, results["velocity_m_s"], color="#1967D2", linewidth=2)
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, results["accel_m_s2"], color="#B06000", linewidth=2)
    axes[2].set_ylabel("Accel (m/s²)")
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    config = RocketConfig()
    out = simulate_ascent(config)
    print(f"Apogee: {out['apogee_m']:.1f} m ({out['apogee_ft']:.0f} ft) at t = {out['t_apogee_s']:.2f} s")
    print(f"Max Velocity: {out['max_velocity_m_s']:.1f} m/s")
    plot_flight_profile(out, save_path="ascent_profile.png")