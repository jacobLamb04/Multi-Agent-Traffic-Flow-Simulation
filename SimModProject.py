import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# --- 1. Simulation Constants ---
num_cars = 45
road_length = 600.0  
dt = 0.1
v_limit = 22.0       
light_pos = 300.0    
bottleneck_pos = (450, 520) 
CAR_LENGTH = 5.0 

# --- 2. Initialization ---
types = np.random.choice(['truck', 'car'], size=num_cars, p=[0.2, 0.8])
max_speeds = np.array([10.0 if t == 'truck' else v_limit for t in types])
accel_caps = np.array([0.8 if t == 'truck' else 2.5 for t in types])
positions = np.linspace(0, road_length, num_cars, endpoint=False)
velocities = max_speeds * 0.5
lanes = np.random.randint(0, 2, size=num_cars)

def get_accel(v, dv, s, v0, a_max):
    if s <= 0.1: return -30.0 
    s0, T, b = 4.5, 1.5, 4.0  
    s_star = s0 + v * T + (v * dv) / (2 * np.sqrt(a_max * b))
    return a_max * (1 - (v / v0)**4 - (s_star / s)**2)

# --- 3. Visuals ---
plt.ion() 
fig, ax = plt.subplots(figsize=(15, 5))
ax.set_facecolor('#1a1a1a')
ax.set_xlim(0, road_length)
ax.set_ylim(-0.8, 1.8)
ax.axhline(0.5, color='white', linestyle='--', alpha=0.4)

sizes = [220 if t == 'truck' else 90 for t in types]
scat = ax.scatter(positions, lanes, c='green', s=sizes, edgecolors='white', marker='s', zorder=3)
light_gfx = ax.scatter([light_pos], [1.4], c='green', s=250, marker='o', edgecolors='white', zorder=4)
bottleneck_rect = Rectangle((bottleneck_pos[0], 0.6), bottleneck_pos[1]-bottleneck_pos[0], 0.8, color='orange', alpha=0, zorder=1)
ax.add_patch(bottleneck_rect)
stats_text = ax.text(5, 1.55, '', color='cyan', fontweight='bold', family='monospace')

# --- 4. Main Loop ---
frame = 0
try:
    while plt.fignum_exists(fig.number):
        cycle_frame = frame % 600
        if cycle_frame < 300: light_state, light_color = "GREEN", "#00ff00"
        elif cycle_frame < 350: light_state, light_color = "YELLOW", "yellow"
        else: light_state, light_color = "RED", "red"
        
        is_blocked = (frame % 1000) > 600  
        accels = np.zeros(num_cars)
        new_lanes = lanes.copy()

        for i in range(num_cars):
            # Constraints
            dist_to_light = (light_pos - positions[i]) % road_length
            l_acc = get_accel(velocities[i], velocities[i], dist_to_light, max_speeds[i], accel_caps[i]) if (light_state == "RED" and 0 < dist_to_light < 70) or (light_state == "YELLOW" and 25 < dist_to_light < 70) else 99
            
            dist_to_block = (bottleneck_pos[0] - positions[i]) % road_length
            b_acc = get_accel(velocities[i], velocities[i], dist_to_block, max_speeds[i], accel_caps[i]) if (is_blocked and lanes[i] == 1 and 0 < dist_to_block < 60) else 99

            # Interaction
            same = np.where(lanes == lanes[i])[0]
            leads = same[positions[same] > positions[i]]
            l_idx = leads[np.argmin(positions[leads])] if len(leads) > 0 else same[np.argmin(positions[same])]
            gap = positions[l_idx] - positions[i] if len(leads) > 0 else (road_length - positions[i] + positions[l_idx])
            
            c_acc = get_accel(velocities[i], velocities[i]-velocities[l_idx], gap, max_speeds[i], accel_caps[i])
            accels[i] = min(l_acc, b_acc, c_acc)

            # Collision Logic
            if gap + (velocities[l_idx] - velocities[i]) * dt < CAR_LENGTH:
                velocities[i] = min(velocities[i], velocities[l_idx])
                accels[i] = min(accels[i], 0)
            if gap < 4.6:
                velocities[i] = min(velocities[i], max(0, velocities[l_idx] - 0.5))

            # Lane Change
            if frame % 5 == 0:
                target = 1 - lanes[i]
                if not (is_blocked and target == 1 and bottleneck_pos[0] < positions[i] < bottleneck_pos[1]):
                    idx_t = np.where(lanes == target)[0]
                    t_leads = idx_t[positions[idx_t] > positions[i]]
                    s_f = (positions[t_leads[np.argmin(positions[t_leads])]] - positions[i]) if len(t_leads) > 0 else (road_length - positions[i] + positions[idx_t[np.argmin(positions[idx_t])]])
                    t_fols = idx_t[positions[idx_t] < positions[i]]
                    s_b = (positions[i] - positions[t_fols[np.argmax(positions[t_fols])]]) if len(t_fols) > 0 else (positions[i] + road_length - positions[idx_t[np.argmax(positions[idx_t])]])

                    if s_b > 15 and s_f > 15:
                        if (is_blocked and lanes[i] == 1 and 0 < dist_to_block < 80) or (gap < 25 and s_f > gap + 15):
                            new_lanes[i] = target

        lanes = new_lanes
        velocities = np.clip(velocities + accels * dt, 0, max_speeds)
        positions = (positions + velocities * dt) % road_length
        scat.set_offsets(np.c_[positions, lanes])
        scat.set_color(['#ff4444' if v < 2 else '#4caf50' for v in velocities])
        light_gfx.set_color(light_color)
        bottleneck_rect.set_alpha(0.5 if is_blocked else 0)
        
        # Calculate Efficiency (A+ Metric)
        efficiency = (np.mean(velocities) / v_limit) * 100
        stats_text.set_text(f"TIME: {frame*dt:4.1f}s | EFFICIENCY: {efficiency:4.1f}% | LIGHT: {light_state:6} | BOTTLENECK: {'ON' if is_blocked else 'OFF'}")
        
        plt.draw()
        plt.pause(0.001) 
        frame += 1
except Exception: pass
finally: plt.close('all')