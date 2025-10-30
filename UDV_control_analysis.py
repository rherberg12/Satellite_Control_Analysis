import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.linalg import eig, svd
import control as ct
from mpl_toolkits.mplot3d import Axes3D

class SatelliteControlAnalysis:
    """
    Analyze controllability and stability of satellite 6-DOF control system
    with reaction wheels and thrusters (position + orientation).

    NOTE: Ignores gravity gradient which would be relevant in LEO, but not GEO (current use)
    NOTE: Linearized around equilibrium in Clohessy relative dynamics. Does not capture coupling effects when trying to maintain a specific rate of control.
    """
    
    def __init__(self, config):
        """
        Initialize the satellite control analysis.
        """
        self.mu = 3.986004418e14  # [m3/s2]
        self.R_earth = 6.371e6  # Earth radius [m]
        self.altitude_geo = 35786e3  # [m]
        self.r_geo = self.R_earth + self.altitude_geo
        self.n_geo = np.sqrt(self.mu / self.r_geo**3)  # mean motion

        self.mass = config['mHub']
        self.J = np.array(config["IHubPntBc_B"])
        self.J_inv = np.linalg.inv(self.J)
        self.config = config
        
        # Build control effectiveness matrix
        self.B = self._build_control_matrix()
        
        # State space model: dx/dt = Ax + Bu
        # State: [x, y, z, roll, pitch, yaw, vx, vy, vz, wx, wy, wz] (12 states)
        self.A = self._build_state_matrix()
        
    def _build_control_matrix(self):
        """Build control effectiveness matrix B for 6-DOF system in body frame."""
        B_force_list = []
        B_torque_list = []
        
        # Reaction wheels (torque only, no force)
        if self.config.get('numRWs', 0) > 0:
            wheel_axes = np.array(self.config['rwGsList'])
            for i in range(self.config['numRWs']):
                # No translational force from reaction wheels
                B_force_list.append(np.zeros((3, 1)))
                # Torque = wheel_axis * torque_magnitude
                torque_col = wheel_axes[i, :].reshape(3, 1)
                B_torque_list.append(torque_col)
        
        # Thrusters (both force and torque)
        if self.config.get('numRCSThrusters', 0) > 0:
            positions = np.array(self.config['locs'])
            directions = np.array(self.config['dirs'])
            
            for i in range(self.config['numRCSThrusters']):
                # Force = direction * force_magnitude
                force = directions[i].reshape(3, 1)
                B_force_list.append(force)
                
                # Torque = r x F
                torque = np.cross(positions[i], directions[i])
                B_torque_list.append(torque.reshape(3, 1))
        
        if not B_force_list:
            raise ValueError("No actuators defined!")
        
        # B matrix: 12 x num_actuators
        # Structure:
        # [0:3]   - position (not directly affected)
        # [3:6]   - orientation (not directly affected)
        # [6:9]   - linear velocity (affected by forces)
        # [9:12]  - angular velocity (affected by torques)
        
        B_forces = np.hstack(B_force_list)  # 3 x num_actuators
        B_torques = np.hstack(B_torque_list)  # 3 x num_actuators
        
        B_linear_accel = B_forces / self.mass
        B_angular_accel = self.J_inv @ B_torques
        
        B = np.vstack([
            np.zeros((3, B_forces.shape[1])),  # position derivatives
            np.zeros((3, B_forces.shape[1])),  # orientation derivatives
            B_linear_accel,                     # linear acceleration
            B_angular_accel                      # angular acceleration
        ])
        
        return B
    
    def _build_state_matrix(self, relative_controllability = True, rot = np.eye(3)):
        """Build state matrix A for linearized 6-DOF dynamics in LVLH frame (radial out, along-track, cross-track)."""
        # Linearized around equilibrium (no rotation, no translation).
        # State: [x, y, z, φ, θ, ψ, vx, vy, vz, ωx, ωy, ωz]
        n = self.n_geo
        A = np.zeros((12, 12))
        
        # Orientation derivatives = orientation rates
        A[3:6, 9:12] = np.eye(3)

        # Velocity
        if relative_controllability: # Hill's equations coupling
            A_hill = np.zeros((6,6))
            A_hill[0:3, 3:6] = np.eye(3)
            # position couplings
            A_hill[3, 0] = 3*n**2
            A_hill[5, 2] = -n**2
            # velocity couplings
            A_hill[3, 4] = 2*n
            A_hill[4, 3] = -2*n
            A_hill[0:3, 0:3] = rot @ A_hill[0:3, 0:3] @ rot.T
            A_hill[0:3, 3:6] = rot @ A_hill[0:3, 3:6] @ rot.T
            A_hill[3:6, 0:3] = rot @ A_hill[3:6, 0:3] @ rot.T
            A_hill[3:6, 3:6] = rot @ A_hill[3:6, 3:6] @ rot.T
            A[0:3, 0:3] = A_hill[0:3, 0:3]
            A[0:3, 6:9] = A_hill[0:3, 3:6]
            A[6:9, 0:3] = A_hill[3:6, 0:3]
            A[6:9, 6:9] = A_hill[3:6, 3:6]
        
        return A
    
    ### LQR pulled from BSK

    def compute_Q_R(self):
            # weights
            sigx_weight = self.config['sigx_weight']
            sigy_weight = self.config['sigy_weight']
            sigz_weight = self.config['sigz_weight']

            omegax_weight = self.config['omegax_weight']
            omegay_weight = self.config['omegay_weight']
            omegaz_weight = self.config['omegaz_weight']

            x_weight = self.config['x_weight']
            y_weight = self.config['y_weight']
            z_weight = self.config['z_weight']

            xdot_weight = self.config['xdot_weight']
            ydot_weight = self.config['ydot_weight']
            zdot_weight = self.config['zdot_weight']

            weights_arr = [
                x_weight,
                y_weight,
                z_weight,
                sigx_weight,
                sigy_weight,
                sigz_weight,
                xdot_weight,
                ydot_weight,
                zdot_weight,
                omegax_weight,
                omegay_weight,
                omegaz_weight,
            ]

            control_weights_arr = []
            T_weight = self.config['T_weight']
            RW_weight = self.config['RW_weight']

            # RWs
            num_wheels = self.config.get('numRWs', 0)
            if num_wheels > 0:
                for i in range(num_wheels):
                    control_weights_arr.append(RW_weight)

            # Thrusters
            num_thrusters = self.config.get('numRCSThrusters', 0)
            if num_thrusters > 0:
                for i in range(num_thrusters):
                    control_weights_arr.append(T_weight)

            Q_MAT = np.diag(weights_arr)
            R_MAT = np.diag(control_weights_arr)

            return Q_MAT, R_MAT

    def compute_LQR_K(self):
        Q_MAT, R_MAT = self.compute_Q_R()
        (K, X, E) = ct.lqr(self.A, self.B, Q_MAT, R_MAT)

        return K

    def A_closeLoop_LQR(self):
        K = self.compute_LQR_K()
        A_CL = self.A - (self.B @ K) # x_dot = A_CL x = (A-BK)x = Ax - BKx = Ax + Bu
        return A_CL
    
    def analyze_controllability(self):
        """Analyze controllability of the full 6-DOF system."""
        print("="*70)
        print("FULL 6-DOF CONTROLLABILITY ANALYSIS")
        print("="*70)
        
        n = self.A.shape[0]
        
        # Compute controllability matrix
        C_matrix = self.B.copy()
        for i in range(1, n):
            C_matrix = np.hstack([C_matrix, np.linalg.matrix_power(self.A, i) @ self.B])
        rank = np.linalg.matrix_rank(C_matrix)
        print(f"\nControllability Matrix Rank: {rank}/{n}")
        
        if rank == n:
            print("System is FULLY CONTROLLABLE (12-DOF)")
        else:
            print(f"System is NOT fully controllable")
            print(f"  Rank deficiency: {n - rank} DOF(s) uncontrollable")
        
        # Compute controllability Gramian
        try:
            Wc = ct.gram(ct.ss(self.A, self.B, np.eye(n), 0), 'c')
            eigvals = np.linalg.eigvalsh(Wc)
            eigvals = eigvals[eigvals > 1e-10]  # Filter numerical zeros
            
            print(f"\nControllability Gramian Eigenvalues (all 12):")
            for i, ev in enumerate(eigvals):
                print(f"  λ{i+1}: {ev:.6e}")
            
            if len(eigvals) > 0:
                condition_number = np.max(eigvals) / np.min(eigvals)
                print(f"\nCondition Number: {condition_number:.2e}")
                
                if condition_number < 100:
                    print("Well-conditioned system")
                elif condition_number < 1000:
                    print("Moderately conditioned system")
                else:
                    print("Poorly conditioned system - some directions hard to control")
        except Exception as e:
            print(f"\nWarning: Could not compute controllability Gramian: {e}")
        
        return rank, C_matrix
    
    def analyze_translational_controllability(self):
        """Analyze controllability in 3D translational space."""
        print("\n" + "="*70)
        print("3D TRANSLATIONAL CONTROLLABILITY ANALYSIS")
        print("="*70)
        
        # Extract linear acceleration control matrix (rows 6:9)
        B_trans = self.B[6:9, :]
        
        # SVD of translational control effectiveness matrix
        U, S, Vt = svd(B_trans)
        
        print(f"\nTranslational Control Effectiveness Matrix (B_v): {B_trans.shape}")
        print(f"Singular Values: {S}")
        print(f"Rank: {np.linalg.matrix_rank(B_trans)}/3")
        
        # Analyze controllability per axis
        print("\nControllable Directions:")
        for i in range(len(S)):
            if S[i] > 1e-6:
                direction = U[:, i]
                print(f"  Direction {i+1}: [{direction[0]:+.3f}, {direction[1]:+.3f}, {direction[2]:+.3f}] "
                      f"(σ={S[i]:.6f} m/s²/N)")
        
        if len(S) >= 3 and S[2] > 1e-6:
            print("\nFull 3D translational control authority")
        elif len(S) >= 2 and S[1] > 1e-6:
            print("\n2D translational control only (planar motion)")
        elif len(S) >= 1 and S[0] > 1e-6:
            print("\n1D translational control only (linear motion)")
        else:
            print("\nNo translational control authority")
        
        return S, U, Vt
    
    def analyze_rotational_controllability(self):
        """Analyze controllability in 3D rotational space."""
        print("\n" + "="*70)
        print("3D ROTATIONAL CONTROLLABILITY ANALYSIS")
        print("="*70)
        
        # Extract angular acceleration control matrix (rows 9:12)
        B_rot = self.B[9:12, :]
        
        # SVD of rotational control effectiveness matrix
        U, S, Vt = svd(B_rot)
        
        print(f"\nRotational Control Effectiveness Matrix (B_ω): {B_rot.shape}")
        print(f"Singular Values: {S}")
        print(f"Rank: {np.linalg.matrix_rank(B_rot)}/3")
        
        # Analyze controllability per axis
        print("\nControllable Directions:")
        for i in range(len(S)):
            if S[i] > 1e-6:
                direction = U[:, i]
                axis_names = ['Roll', 'Pitch', 'Yaw']
                dominant_axis = axis_names[np.argmax(np.abs(direction))]
                print(f"  Direction {i+1}: [{direction[0]:+.3f}, {direction[1]:+.3f}, {direction[2]:+.3f}] "
                      f"(σ={S[i]:.6f} rad/s²/Nm, ~{dominant_axis})")
        
        if len(S) >= 3 and S[2] > 1e-6:
            print("\nFull 3D rotational control authority")
        elif len(S) >= 2 and S[1] > 1e-6:
            print("\n2D rotational control only")
        elif len(S) >= 1 and S[0] > 1e-6:
            print("\nLimited to 1D rotational control")
        else:
            print("\nNo rotational control")
        
        return S, U, Vt
    
    def visualize_control_authority(self):
        """Visualize translational and rotational control authority in 3D."""
        B_trans = self.B[6:9, :]
        B_rot = self.B[9:12, :]
        
        U_trans, S_trans, _ = svd(B_trans)
        U_rot, S_rot, _ = svd(B_rot)
        
        fig = plt.figure(figsize=(16, 7))
        
        # Translational control directions
        ax1 = fig.add_subplot(121, projection='3d')
        colors = ['r', 'g', 'b']
        for i in range(min(3, len(S_trans))):
            if S_trans[i] > 1e-6:
                direction = U_trans[:, i]
                ax1.quiver(0, 0, 0, direction[0], direction[1], direction[2],
                          color=colors[i], arrow_length_ratio=0.3, linewidth=3,
                          label=f'σ{i+1}={S_trans[i]:.4f}')
        
        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('Translational Control Authority', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.set_xlim([-1.5, 1.5])
        ax1.set_ylim([-1.5, 1.5])
        ax1.set_zlim([-1.5, 1.5])
        
        # Rotational control directions
        ax2 = fig.add_subplot(122, projection='3d')
        for i in range(min(3, len(S_rot))):
            if S_rot[i] > 1e-6:
                direction = U_rot[:, i]
                ax2.quiver(0, 0, 0, direction[0], direction[1], direction[2],
                          color=colors[i], arrow_length_ratio=0.3, linewidth=3,
                          label=f'σ{i+1}={S_rot[i]:.4f}')
        
        ax2.set_xlabel('Roll')
        ax2.set_ylabel('Pitch')
        ax2.set_zlabel('Yaw')
        ax2.set_title('Rotational Control Authority', fontsize=12, fontweight='bold')
        ax2.legend()
        ax2.set_xlim([-1.5, 1.5])
        ax2.set_ylim([-1.5, 1.5])
        ax2.set_zlim([-1.5, 1.5])
        
        plt.tight_layout()

        return fig
    
    def analyze_observability(self, C=None):
        """
        Analyze observability of the 6-DOF system.
        
        Parameters:
        -----------
        C : array_like, optional
            Output matrix. If None, assumes all states are measured.
        """
        print("\n" + "="*70)
        print("OBSERVABILITY ANALYSIS")
        print("="*70)
        
        if C is None:
            C = np.eye(self.A.shape[0])
            print("\nAssuming full state measurement")
        
        n = self.A.shape[0]
        
        # Compute observability matrix
        O_matrix = C.copy()
        for i in range(1, n):
            O_matrix = np.vstack([O_matrix, C @ np.linalg.matrix_power(self.A, i)])
        
        rank = np.linalg.matrix_rank(O_matrix)
        print(f"\nObservability Matrix Rank: {rank}/{n}")
        
        if rank == n:
            print("System is FULLY OBSERVABLE")
        else:
            print(f"System is NOT fully observable (rank deficiency: {n - rank})")
        
        return rank, O_matrix
    
    def analyze_poles_stability(self):
        """Analyze system poles and stability."""
        print("\n" + "="*70)
        print("POLE ANALYSIS & STABILITY")
        print("="*70)
        
        eigenvalues, eigenvectors = eig(self.A)
        
        print(f"\nSystem Poles (Eigenvalues):")
        for i, ev in enumerate(eigenvalues):
            if np.isreal(ev):
                print(f"  λ{i+1}: {ev.real:.6f}")
            else:
                print(f"  λ{i+1}: {ev.real:.6f} ± {abs(ev.imag):.6f}j")
        
        # Stability analysis
        max_real = np.max(eigenvalues.real)
        
        print(f"\nStability Margin: {-max_real:.6f}")
        if max_real < -1e-10:
            print("System is STABLE (all poles in LHP)")
        elif abs(max_real) < 1e-10:
            print("System is MARGINALLY STABLE (poles on imaginary axis)")
            print("  Note: This is expected for uncontrolled orbital dynamics")
        else:
            print("System is UNSTABLE (poles in RHP)")
        
        # Plot poles
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Full pole plot
        ax1.scatter(eigenvalues.real, eigenvalues.imag, s=100, c='red', marker='x', linewidths=2)
        ax1.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax1.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel('Real Part')
        ax1.set_ylabel('Imaginary Part')
        ax1.set_title('A-matrix Pole-Zero Map (Full View)')
        ax1.axis('equal')
        
        # Zoomed pole plot
        ax2.scatter(eigenvalues.real, eigenvalues.imag, s=100, c='red', marker='x', linewidths=2)
        ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
        ax2.axvline(x=0, color='k', linestyle='-', linewidth=0.5)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlabel('Real Part')
        ax2.set_ylabel('Imaginary Part')
        ax2.set_title('A-matrix Pole-Zero Map (Zoomed)')
        
        # Auto-zoom to relevant region
        margin = 0.1
        if len(eigenvalues) > 0:
            x_range = max(abs(eigenvalues.real.max()), abs(eigenvalues.real.min()), 1e-3)
            y_range = max(abs(eigenvalues.imag.max()), abs(eigenvalues.imag.min()), 1e-3)
            ax2.set_xlim([-x_range - margin, x_range + margin])
            ax2.set_ylim([-y_range - margin, y_range + margin])
        
        plt.tight_layout()
        
        return fig, eigenvalues
    
    def plot_axis_frequency_response(self, freq_range=None, state_names = ['vx', 'vy', 'vz', 'ωx', 'ωy', 'ωz']):
        """
        Perform axis-by-axis frequency response analysis (Bode & Nyquist)
        for both translational and rotational authority.
        """
        print("\n" + "="*70)
        print("AXIS-BY-AXIS FREQUENCY RESPONSE ANALYSIS")
        print("="*70)

        # Default frequency sweep (log scale)
        if freq_range is None:
            freq_range = np.logspace(-4, 4, 500)  # 0.0001 → 10 rad/s

        # Define indices
        translational_outputs = [6, 7, 8]
        rotational_outputs = [9, 10, 11]
        outputs = translational_outputs + rotational_outputs

        bode_figs = []
        nyquist_figs = []

        for i, out_idx in enumerate(outputs):
            C = np.zeros((1, self.A.shape[0]))
            C[0, out_idx] = 1
            D = np.zeros((1, self.B.shape[1]))
            sys = ct.ss(self.A, self.B, C, D)

            # Frequency response
            mag, phase, omega = ct.freqresp(sys, freq_range)
            mag = np.squeeze(mag)
            phase = np.squeeze(phase)

            # Combine multiple inputs if necessary
            if mag.ndim > 1:
                mag = np.linalg.norm(mag, axis=0)
                phase = np.angle(np.sum(np.exp(1j*phase), axis=0))

            # ----------------- BODE -----------------
            fig_bode, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
            fig_bode.suptitle(f"Bode Plot: {state_names[i]}", fontsize=14, fontweight='bold')

            ax_mag.semilogx(omega, 20*np.log10(mag), color='tab:blue')
            ax_mag.set_ylabel("Magnitude (dB)")
            ax_mag.grid(True, alpha=0.3)

            ax_phase.semilogx(omega, np.unwrap(phase)*180/np.pi, color='tab:orange')
            ax_phase.set_ylabel("Phase (deg)")
            ax_phase.set_xlabel("Frequency (rad/s)")
            ax_phase.grid(True, alpha=0.3)

            plt.tight_layout()
            bode_figs.append(fig_bode)

            # ----------------- NYQUIST -----------------
            fig_nyquist, ax_ny = plt.subplots(figsize=(6, 6))
            fig_nyquist.suptitle(f"Nyquist Plot for all Actuators: {state_names[i]}", fontsize=14, fontweight='bold')

            resp = np.squeeze(ct.freqresp(sys, freq_range)[0])
            ax_ny.plot(resp.real, resp.imag, label=f'{state_names[i]}')
            ax_ny.plot(resp.real, -resp.imag, '--', color='gray', alpha=0.5)
            ax_ny.plot(-1, 0, 'rx', label='-1+j0')
            ax_ny.set_ylabel("Imaginary Part")
            ax_ny.set_xlabel("Real Part")
            ax_ny.set_title(state_names[i])
            ax_ny.axis('equal')
            ax_ny.grid(True, alpha=0.3)

            nyquist_figs.append(fig_nyquist)

        return bode_figs, nyquist_figs
    
    def print_control_summary(self):
        """Print comprehensive control authority summary."""
        print("\n" + "="*70)
        print("CONTROL AUTHORITY SUMMARY")
        print("="*70)
        
        B_trans = self.B[6:9, :]
        B_rot = self.B[9:12, :]
        
        S_trans = svd(B_trans, compute_uv=False)
        S_rot = svd(B_rot, compute_uv=False)
        
        print("\nACTUATOR CONFIGURATION:")
        print(f"  Reaction Wheels: {self.config.get('numRWs', 0)}")
        print(f"  Thrusters: {self.config.get('numRCSThrusters', 0)}")
        print(f"  Total Actuators: {self.B.shape[1]}")
        
        print("\nTRANSLATIONAL CONTROL:")
        print(f"  Rank: {np.linalg.matrix_rank(B_trans)}/3")
        print(f"  Max acceleration singular value: {np.max(S_trans):.6f}")
        print(f"  Min acceleration singular value: {np.min(S_trans[S_trans > 1e-10]):.6f}")
        
        print("\nROTATIONAL CONTROL:")
        print(f"  Rank: {np.linalg.matrix_rank(B_rot)}/3")
        print(f"  Max angular accel singular value: {np.max(S_rot):.6f} ")
        print(f"  Min angular accel singular value: {np.min(S_rot[S_rot > 1e-10]):.6f}")

        # -----------------------------
        # PLOT ACTUATOR AXES (real config)
        # -----------------------------
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection='3d')

        origin = np.zeros(3)

        # --- Reaction Wheels ---
        rw_axes = self.config.get("rwGsList", [])
        rw_locs = self.config.get("rwB_BList", [])
        for i, (axis, loc) in enumerate(zip(rw_axes, rw_locs)):
            axis = np.array(axis)
            loc = np.array(loc)
            axis_norm = axis / np.linalg.norm(axis)
            ax.quiver(*loc, *axis_norm, color='blue', length=0.1, normalize=True, label='RW' if i == 0 else "")
            ax.scatter(*loc, color='blue')  # plot the RW location
        
        # --- RCS Thrusters ---
        thr_dirs = self.config.get("dirs", [])
        thr_locs = self.config.get("locs", [])
        for i, (dir_vec, loc) in enumerate(zip(thr_dirs, thr_locs)):
            dir_vec = np.array(dir_vec)
            loc = np.array(loc)
            dir_norm = dir_vec / np.linalg.norm(dir_vec)
            ax.quiver(*loc, *dir_norm, color='red', length=0.1, normalize=True, label='Thruster' if i == 0 else "")
            ax.scatter(*loc, color='red')  # plot thruster location

        # Formatting
        ax.set_xlabel('X [m]')
        ax.set_ylabel('Y [m]')
        ax.set_zlabel('Z [m]')
        ax.set_title('Reaction Wheel and Thruster Axes')
        ax.legend()
        ax.set_box_aspect([1,1,1])
        
        return fig


# Example usage
if __name__ == "__main__":
    '''
    Design Goals:
    Full DOF control with relatively equal eigenvalues and singular values to equal use (when in symmetric systems).
    Bode Plot should have gain and phase margins that are positive, negative means its unstable. Gain Margins (>6 dB), Phase Margin (30-60 deg)
       Gain Margin = when phase is -180deg -> 0dB - gain value | Phase Margin = when gain is 0dB -> -180deg - phase margin

    '''

    phi = 0.0
    theta = np.atan(0.5)

    config = {
        'mHub': 50,
        "IHubPntBc_B": [
                [6.167,  0.0,  .00],
                [ 0.0, 6.67,  .00],
                [ .00,  .00, .83]
                ],
        # 'RWConstellationStates' in BSK Vehicle Constants
        "numRWs": 3,
        "rwGsList": [[1.0,  0.0,  0.0], # spin axis
                    [0.0,  1.0,  0.0],
                    [0.0,  0.0,  1.0]],
        "rwB_BList": [[0.01,  -0.025, 0.0], # location
                    [0.025,  0.01, -0.01],
                    [0.025, -0.04,  0.01]],
        "rwMaxTorque": 0.02,
        "rwMinTorque": 0.0000,
        # "rwCoulombBase": 0.001,
        "rwCoulombBase": 0.00246, # Paper: "Health Monitoring for Spacecraft Reaction Wheels"
        "rwJs": 0.06/(6000.0*0.9/2.0*np.pi), 
        "Omega_max": 6000.0*0.9/(60.0)*2.0*np.pi, # rpm, UPDATE SPIN RATE?
        "frictionTorque": 0.00540,  # Paper: "Health Monitoring for Spacecraft Reaction Wheels"

        # 'RCSThrusterEffector' in BSK Vehicle Constants
        "numRCSThrusters": 5,
        "maxThrust": 0.04,
        "steadyIsp": 90.0,
        "minOnTime": 0.10,
        "rampSteps": 2,
        "locs": [
                [0.0, 0.0, -0.2],
                [-0.1, 0.2, 0.0],
                [-0.1, -0.2, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.0, 0.2]],
        "dirs": [
            [0., 0., -1.0],
            [-np.sin(theta)*np.cos(phi), np.cos(theta)*np.cos(phi), -np.sin(phi)],
            [-np.sin(theta)*np.cos(phi), -np.cos(theta)*np.cos(phi), -np.sin(phi)],
            [1.0, 0.0, -np.sin(phi)],
            [0.0, 0.0, 1.0]],

        # 'LQRDeriver' in BSK Vehicle Constants
        "dt": 0.10,  # [s], control update frequency
        "numThrustersToUse": 5,  # max number of thrusters active at once
        "A": np.matrix(
            [
                [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
        "sigx_weight": 800,
        "sigy_weight": 800,
        "sigz_weight": 1500,
        "omegax_weight": 200,
        "omegay_weight": 200,
        "omegaz_weight": 200,
        "x_weight": 60.0,
        "y_weight": 60.0,
        "z_weight": 60.0,
        "xdot_weight": 80,
        "ydot_weight": 80,
        "zdot_weight": 80,
        "T_weight": 1,
        "RW_weight": 1,
    }
    
    print("FULL 6-DOF SATELLITE CONTROL ANALYSIS")
    print("Configuration: Reaction Wheels + Thrusters")
    print("="*70)
    
    analyzer = SatelliteControlAnalysis(config)
    
    # System analysis
    visualizer = analyzer.print_control_summary()
    rank, C_matrix = analyzer.analyze_controllability()
    S_trans, U_trans, Vt_trans = analyzer.analyze_translational_controllability()
    S_rot, U_rot, Vt_rot = analyzer.analyze_rotational_controllability()
    # obs_rank, O_matrix = analyzer.analyze_observability()
    control_authority_fig = analyzer.visualize_control_authority()

    open = False
    closed = True
    if open:
        # No controller open-loop frequency response analysis
        poles_fig, poles = analyzer.analyze_poles_stability()
        fig_bode_open, fig_nyquist_open = analyzer.plot_axis_frequency_response(state_names = ['vx', 'vy', 'vz', 'ωx', 'ωy', 'ωz'])
    elif closed:
        # LQR controller closed-loop frequency response analysis
        A_ctrl = config['A'] # A matrix used for LQR, likely formulated for linearized MRP dynamics
        A_CL = analyzer.A_closeLoop_LQR()
        analyzer.A = A_CL
        poles_fig_closed, eigenvalues_closed = analyzer.analyze_poles_stability()
        fig_bode_closed, fig_nyquist_closed = analyzer.plot_axis_frequency_response(state_names = ['vx', 'vy', 'vz', 'dsigx', 'dsigy', 'dsigz'])
        
    plt.show()
