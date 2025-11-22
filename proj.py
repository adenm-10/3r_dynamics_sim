import pygame
import numpy as np
import time

import matplotlib.pyplot as plt

PIXELS_PER_METER = 75
def m_to_pix(d):
    return d * PIXELS_PER_METER

def plot_metrics(time_data, joint_data):
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle('3R Robot Joint Dynamics Comparison', fontsize=16, fontweight='bold')

    # Joint 1 plots
    axes[0, 0].plot(time_data, joint_data[0], 'r-', linewidth=2)
    axes[0, 0].set_ylabel('Acceleration (rad/s²)', fontsize=10)
    axes[0, 0].set_title('Joint 1', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    axes[1, 0].plot(time_data, joint_data[1], 'g-', linewidth=2)
    axes[1, 0].set_ylabel('Velocity (rad/s)', fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)

    axes[2, 0].plot(time_data, joint_data[2], 'b-', linewidth=2)
    axes[2, 0].set_ylabel('Position (rad)', fontsize=10)
    axes[2, 0].set_xlabel('Time (s)', fontsize=10)
    axes[2, 0].grid(True, alpha=0.3)

    # Joint 2 plots
    axes[0, 1].plot(time_data, joint_data[3], 'r-', linewidth=2)
    axes[0, 1].set_title('Joint 2', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 1].plot(time_data, joint_data[4], 'g-', linewidth=2)
    axes[1, 1].grid(True, alpha=0.3)

    axes[2, 1].plot(time_data, joint_data[5], 'b-', linewidth=2)
    axes[2, 1].set_xlabel('Time (s)', fontsize=10)
    axes[2, 1].grid(True, alpha=0.3)

    # Joint 3 plots
    axes[0, 2].plot(time_data, joint_data[6], 'r-', linewidth=2)
    axes[0, 2].set_title('Joint 3', fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3)

    axes[1, 2].plot(time_data, joint_data[7], 'g-', linewidth=2)
    axes[1, 2].grid(True, alpha=0.3)

    axes[2, 2].plot(time_data, joint_data[8], 'b-', linewidth=2)
    axes[2, 2].set_xlabel('Time (s)', fontsize=10)
    axes[2, 2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('plot.png', dpi=300, bbox_inches='tight')
    plt.show()

def forward_dynamics(cur_pose, T):
    p1 = cur_pose["joint_1"]["ang"]
    p2 = cur_pose["joint_2"]["ang"]
    p3 = cur_pose["joint_3"]["ang"]

    dp1 = cur_pose["joint_1"]["vel"]
    dp2 = cur_pose["joint_2"]["vel"]
    dp3 = cur_pose["joint_3"]["vel"]

    g = 9.8

    M = np.array([[
                    6 + 4 * np.cos(p2) + 2 * np.cos(p2 + p3) + 2 * np.cos(p3), 
                    3 + 2 * np.cos(p2) + 1 * np.cos(p2 + p3) + 2 * np.cos(p3), 
                    1 + 0 * np.cos(p2) + 1 * np.cos(p2 + p3) + 1 * np.cos(p3)
                ],
                [
                    3 + 2 * np.cos(p2) + 1 * np.cos(p2 + p3) + 2 * np.cos(p3), 
                    3 + 0 * np.cos(p2) + 0 * np.cos(p2 + p3) + 2 * np.cos(p3), 
                    1 + 0 * np.cos(p2) + 0 * np.cos(p2 + p3) + 1 * np.cos(p3)],
                [
                    1 + 0 * np.cos(p2) + 1 * np.cos(p2 + p3) + 1 * np.cos(p3),
                    1 + 0 * np.cos(p2) + 0 * np.cos(p2 + p3) + 1 * np.cos(p3),
                    1 + 0 * np.cos(p2) + 0 * np.cos(p2 + p3) + 0 * np.cos(p3),
                ]])
    
    C = np.array([-(np.sin(p2)        * dp2 * (4 * dp1 + 2 * dp2) 
                    + np.sin(p2 + p3) * (dp2 + dp3) * (2 * dp1 + dp2 + dp3) 
                    + np.sin(p3)      * dp3 * (2 * dp1 + 2 * dp2 + dp3)),
                  np.sin(p2)          * 2 * (dp1 ** 2) 
                    + np.sin(p2 + p3) * (dp1 ** 2) 
                    - np.sin(p3)      * dp3 * (2 * dp1 + 2 * dp2 + dp3),
                  np.sin(p2 + p3)     * (dp1 ** 2) 
                    + np.sin(p3)      * ((dp1 + dp2) ** 2)
                  ])

    G = np.array([g * (3 * np.cos(p1) + 2 * np.cos(p1 + p2) + np.cos(p1 + p2 + p3)),
                  g * (2 * np.cos(p1 + p2) + np.cos(p1 + p2 + p3)),
                  g * (np.cos(p1 + p2 + p3))])
    
    ddp = np.linalg.solve(M, T - C - G)
    return ddp

def run_sim(L1, L2, L3, 
            t_1_0, t_2_0, t_3_0, 
            v_1_0, v_2_0, v_3_0,
            visualize=True,
            sim_duration=30,
            dt=0.001):

    time_data = []
    joint_data = [[] for _ in range(9)]
    
    # Initialize pygame only if visualizing
    if visualize:
        pygame.init()
        screen = pygame.display.set_mode((1280, 720))
        clock = pygame.time.Clock()
        target_fps = 60  # Target frame rate for visualization
        L1_pix = m_to_pix(L1)
        L2_pix = m_to_pix(L2)
        L3_pix = m_to_pix(L3)
        center = (screen.get_width() / 2, screen.get_height() / 2)
        joint_1 = [center[0] + L1_pix * np.cos(t_1_0), 
                   center[1] - L1_pix * np.sin(t_1_0)]
        
        joint_2 = [joint_1[0] + L2_pix * np.cos(t_1_0 + t_2_0),
                   joint_1[1] - L2_pix * np.sin(t_1_0 + t_2_0)]
        
        joint_3 = [joint_2[0] + L3_pix * np.cos(t_1_0 + t_2_0 + t_3_0),
                   joint_2[1] - L3_pix * np.sin(t_1_0 + t_2_0 + t_3_0)]
    else:
        joint_1 = joint_2 = joint_3 = None

    # Initialize robot state
    cur_pose = {
                "base":    center if visualize else None,
                "joint_1": {"pos": joint_1,
                            "ang": t_1_0,
                            "vel": v_1_0,
                            "acc": 0},
                "joint_2": {"pos": joint_2,
                            "ang": t_2_0,
                            "vel": v_2_0,
                            "acc": 0},
                "joint_3": {"pos": joint_3,
                            "ang": t_3_0,
                            "vel": v_3_0,
                            "acc": 0},
               }

    T = np.array([0, 0, 0])  # Applied torques
    sim_time = 0.0  # Simulation time (independent of real time)
    running = True

    print(f"Running simulation: visualize={visualize}, duration={sim_duration}s, dt={dt}s")

    while running and sim_time < sim_duration:
        if visualize:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

        # Physics update
        ddp = forward_dynamics(cur_pose, T)
        
        # Update velocities and angles using fixed timestep
        cur_pose["joint_1"]["vel"] += ddp[0] * dt
        cur_pose["joint_2"]["vel"] += ddp[1] * dt
        cur_pose["joint_3"]["vel"] += ddp[2] * dt

        cur_pose["joint_1"]["ang"] += cur_pose["joint_1"]["vel"] * dt
        cur_pose["joint_2"]["ang"] += cur_pose["joint_2"]["vel"] * dt
        cur_pose["joint_3"]["ang"] += cur_pose["joint_3"]["vel"] * dt

        if visualize:
            # Recalculate positions using current angles
            joint_1 = [center[0] + L1_pix * np.cos(cur_pose["joint_1"]["ang"]), 
                       center[1] - L1_pix * np.sin(cur_pose["joint_1"]["ang"])]
        
            joint_2 = [joint_1[0] + L2_pix * np.cos(cur_pose["joint_1"]["ang"] + cur_pose["joint_2"]["ang"]),
                       joint_1[1] - L2_pix * np.sin(cur_pose["joint_1"]["ang"] + cur_pose["joint_2"]["ang"])]
            
            joint_3 = [joint_2[0] + L3_pix * np.cos(cur_pose["joint_1"]["ang"] + cur_pose["joint_2"]["ang"] + cur_pose["joint_3"]["ang"]),
                       joint_2[1] - L3_pix * np.sin(cur_pose["joint_1"]["ang"] + cur_pose["joint_2"]["ang"] + cur_pose["joint_3"]["ang"])]

            # Update positions in cur_pose
            cur_pose["joint_1"]["pos"] = joint_1
            cur_pose["joint_2"]["pos"] = joint_2
            cur_pose["joint_3"]["pos"] = joint_3

            # Draw Robot
            screen.fill("white")
            pygame.draw.circle(screen, "red",   cur_pose["base"], 10)
            pygame.draw.circle(screen, "blue",  cur_pose["joint_1"]["pos"], 10)
            pygame.draw.circle(screen, "green", cur_pose["joint_2"]["pos"], 10)
            pygame.draw.circle(screen, "pink",  cur_pose["joint_3"]["pos"], 10)
            pygame.draw.line(  screen, "black", cur_pose["base"],           cur_pose["joint_1"]["pos"], 10)
            pygame.draw.line(  screen, "black", cur_pose["joint_1"]["pos"], cur_pose["joint_2"]["pos"], 10)
            pygame.draw.line(  screen, "black", cur_pose["joint_2"]["pos"], cur_pose["joint_3"]["pos"], 10)
            pygame.display.flip()
            
            # Maintain target frame rate
            clock.tick(target_fps)

        sim_time += dt
        time_data.append(sim_time)
        
        joint_data[0].append(ddp[0])                           # joint1_acc
        joint_data[1].append(cur_pose["joint_1"]["vel"])       # joint1_vel
        joint_data[2].append(cur_pose["joint_1"]["ang"])       # joint1_pos
        
        joint_data[3].append(ddp[1])                           # joint2_acc
        joint_data[4].append(cur_pose["joint_2"]["vel"])       # joint2_vel
        joint_data[5].append(cur_pose["joint_2"]["ang"])       # joint2_pos
        
        joint_data[6].append(ddp[2])                           # joint3_acc
        joint_data[7].append(cur_pose["joint_3"]["vel"])       # joint3_vel
        joint_data[8].append(cur_pose["joint_3"]["ang"])       # joint3_pos

    if visualize:
        pygame.quit()
    
    print(f"Simulation complete: {len(time_data)} steps, final time = {sim_time:.3f}s")
    
    # Plot results
    plot_metrics(time_data, joint_data)

if __name__ == "__main__":

    L1 = 1
    L2 = 1
    L3 = 1

    t_1_0 = 0
    t_2_0 = 0
    t_3_0 = 0

    v_1_0 = 0
    v_2_0 = 0
    v_3_0 = 0
    
    fps = 45
    run_sim(L1, L2, L3, t_1_0, t_2_0, t_3_0, v_1_0, v_2_0, v_3_0,
            visualize=False, sim_duration=2, dt=1/fps)