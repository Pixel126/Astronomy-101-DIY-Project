import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ============================================================
# ORBIT SIMULATOR
# ------------------------------------------------------------
# Simulates a smaller body orbiting a much larger body using
# Newton's law of gravitation.
#
# Force magnitude:
#     F = G * M * m / r^2
#
# Acceleration of the orbiting body:
#     a = F / m = G * M / r^2
#
# Vector form:
#     a = -G * M * r_vec / |r|^3
# ============================================================

# -----------------------
# Constants / parameters
# -----------------------
G = 1.0              # Gravitational constant (scaled units)
M = 1.0           # Central mass
dt = 1            # Time step
steps_per_frame = 5  # Physics updates per animation frame
trail_length = 1000  # Number of past points to display

# -----------------------
# Initial conditions
# -----------------------
# Position of orbiting body
position = np.array([10.0, 0.0], dtype=float)

# For a near-circular orbit, velocity ~ sqrt(G*M/r)
r0 = np.linalg.norm(position)
circular_speed = np.sqrt(G * M / r0)

# Try changing the multiplier:
# 1.0   -> near circular
# <1.0  -> more elliptical, possibly crash inward
# >1.0  -> larger orbit or escape if too high
velocity = np.array([0.0, 1.0 * circular_speed], dtype=float)

# Store trajectory
trail = [position.copy()]

# -----------------------
# Physics function
# -----------------------
def acceleration(pos: np.ndarray) -> np.ndarray:
    """
    Compute gravitational acceleration toward the origin,
    where the large mass M is fixed.
    """
    r = np.linalg.norm(pos)

    # Prevent division by zero if the small mass gets too close
    if r < 1e-6:
        return np.array([0.0, 0.0])

    # a = -G * M * r_vec / |r|^3
    return -G * M * pos / (r**3)

# -----------------------
# Better integrator: leapfrog
# More stable than simple Euler
# -----------------------
def step():
    global position, velocity, trail

    # Velocity half-step
    a1 = acceleration(position)
    velocity_half = velocity + 0.5 * a1 * dt

    # Position full-step
    position = position + velocity_half * dt

    # New acceleration
    a2 = acceleration(position)

    # Velocity second half-step
    velocity = velocity_half + 0.5 * a2 * dt

    trail.append(position.copy())
    if len(trail) > trail_length:
        trail.pop(0)

# -----------------------
# Energy (for display)
# -----------------------
def total_energy(pos: np.ndarray, vel: np.ndarray) -> float:
    r = np.linalg.norm(pos)
    kinetic = 0.5 * np.dot(vel, vel)
    potential = -G * M / r
    return kinetic + potential

# -----------------------
# Plot setup
# -----------------------
fig, ax = plt.subplots(figsize=(7, 7))
ax.set_aspect('equal')
ax.set_xlim(-20, 20)
ax.set_ylim(-20, 20)
ax.set_title("2D Orbit Simulation")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.grid(True, alpha=0.3)

# Central mass at origin
central_body, = ax.plot(0, 0, 'yo', markersize=12, label='Central Mass')

# Orbiting body
orbiting_body, = ax.plot([], [], 'bo', markersize=6, label='Orbiting Mass')

# Trail line
trail_line, = ax.plot([], [], '-', linewidth=1)

# Text info
info_text = ax.text(
    0.02, 0.98, "",
    transform=ax.transAxes,
    va='top',
    ha='left',
    fontsize=10,
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8)
)

ax.legend()

# -----------------------
# Animation functions
# -----------------------
def init():
    orbiting_body.set_data([], [])
    trail_line.set_data([], [])
    info_text.set_text("")
    return orbiting_body, trail_line, info_text

def update(frame):
    for _ in range(steps_per_frame):
        step()

    trail_array = np.array(trail)

    orbiting_body.set_data([position[0]], [position[1]])
    trail_line.set_data(trail_array[:, 0], trail_array[:, 1])

    r = np.linalg.norm(position)
    speed = np.linalg.norm(velocity)
    energy = total_energy(position, velocity)

    info_text.set_text(
        f"r = {r:.3f}\n"
        f"speed = {speed:.3f}\n"
        f"energy = {energy:.3f}"
    )

    return orbiting_body, trail_line, info_text

ani = FuncAnimation(
    fig,
    update,
    init_func=init,
    frames=2000,
    interval=20,
    blit=True
)

plt.show()