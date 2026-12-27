#include <complex.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/stat.h>

#include "util.h"


#define JUMP_PHOTON_ANNIHILATION          0
// sigma z
#define JUMP_DEPHASING_SAME_SPIN          1
#define JUMP_DEPHASING_LOWER_SPIN         2
#define JUMP_DEPHASING_UPPER_SPIN         3
// sigma -
#define JUMP_EMISSION_SAME_SPIN           4
#define JUMP_EMISSION_LOWER_SPIN          5
#define JUMP_EMISSION_UPPER_SPIN          6
// sigma +
#define JUMP_PUMPING_SAME_SPIN            7
#define JUMP_PUMPING_LOWER_SPIN           8
#define JUMP_PUMPING_UPPER_SPIN           9
// a^dagger sigma -
#define JUMP_CAVITY_EMISSION_SAME_SPIN    10
#define JUMP_CAVITY_EMISSION_LOWER_SPIN   11
#define JUMP_CAVITY_EMISSION_UPPER_SPIN   12
// a sigma +
#define JUMP_CAVITY_ABSORPTION_SAME_SPIN  13
#define JUMP_CAVITY_ABSORPTION_LOWER_SPIN 14
#define JUMP_CAVITY_ABSORPTION_UPPER_SPIN 15

#define JUMP_COUNT                        16
#define EFFECTIVE_HAMILTONIAN             JUMP_COUNT // if index runs to end of table, i.e. no jump chosen


struct WaveVector {
	int64 two_j_sector;
  int64 n, a; // state is reduced to pair of numbers!
};


// Tables for storing average expectation values of all simulations
double complex expectation[THREAD_COUNT][OUTPUT_COUNT][OBSERVABLES_COUNT] = {0};


double cnorm(double complex z) {
	return creal(z * conj(z));
}


// ============================================================================================================
// Collective J  operator factors for changing symmetry sectors
// ============================================================================================================
// source: Chase and Geremia, Collective processes of an ensemble of spin-1/2 particles, 2008
//    doi: 10.1103/PhysRevA.78.052101
//
// source: Bastin and Martin, Permutationally invariant processes in open multiqudit systems, 2025
//    doi: 10.1088/1751-8121/addfc1
//
// independently verified by Lloyd, Keeling and Ziolkowska,  Permutation-symmetric quantum trajectories, 2026
//
// Note: the same_spin and lower_spin factors are undefined at J = 0, however, in this case, M = 0 is
//       the only allowed state, therefore all factors M, (J+M) and (J-M) are zero, so transitions of
//       same and lower J are forbidden - which can be confirmed by computing the factors for a basis, e.g. Jz,
//       J+ and J-. Therefore, for J = 0, these factors simply return 0.
// ============================================================================================================

double  compute_same_spin_factor(double J) { return (J == 0) ? 0 : (N/2.0 + 1) / (2*J*(J + 1)); }
double compute_lower_spin_factor(double J) { return (J == 0) ? 0 : (N/2.0 + J + 1) / (2*J*(2*J + 1)); }
double compute_upper_spin_factor(double J) { return (N/2.0 - J) / (2*(J + 1)*(2*J + 1)); }

// ============================================================================================================


atomic_int thread_sync_counter = 0;
atomic_int thread_done_counter = 0;

double start_real_time = 0;
uint64_t seed_salt = 0;


void run_simulation(size_t simulation_index, size_t thread_index) {
	init_random_state(simulation_index ^ seed_salt);

	struct WaveVector wave = {
    .two_j_sector = N,
    .a = 0,
	};

#ifdef SB_ANGLE
  wave.n = (SB_ANGLE == 0) ? N : 0;
#else
  wave.n = (2*M_STATE + N)/2;
#endif

	double J = wave.two_j_sector / 2.0;
	double  same_spin_factor = compute_same_spin_factor(J);
	double lower_spin_factor = compute_lower_spin_factor(J);
	double upper_spin_factor = compute_upper_spin_factor(J);

	double next_write = 0;
	size_t write_index = 0;
	double time = 0;

	while (write_index < OUTPUT_COUNT) {
		double jump_table[JUMP_COUNT] = {0};

    int64 two_m = 2*wave.n - N;
    int64 a = wave.a;

		double m = two_m / 2.0;
		int64 jpm = (wave.two_j_sector + two_m) / 2;
		int64 jmm = (wave.two_j_sector - two_m) / 2;

		jump_table[JUMP_PHOTON_ANNIHILATION]  = a;
		jump_table[JUMP_DEPHASING_SAME_SPIN]  = m * m;
		jump_table[JUMP_DEPHASING_LOWER_SPIN] = jmm * jpm;
		jump_table[JUMP_DEPHASING_UPPER_SPIN] = (jmm + 1) * (jpm + 1);
		jump_table[JUMP_EMISSION_SAME_SPIN]   = (jmm + 1) * jpm;
		jump_table[JUMP_EMISSION_LOWER_SPIN]  = (jpm - 1) * jpm;
		jump_table[JUMP_EMISSION_UPPER_SPIN]  = (jmm + 1) * (jmm + 2);
		jump_table[JUMP_PUMPING_SAME_SPIN]    = (jpm + 1) * jmm;
		jump_table[JUMP_PUMPING_LOWER_SPIN]   = (jmm - 1) * jmm;
		jump_table[JUMP_PUMPING_UPPER_SPIN]   = (jpm + 1) * (jpm + 2);

		jump_table[JUMP_CAVITY_EMISSION_SAME_SPIN]    = (jmm + 1) * jpm * (a + 1);
		jump_table[JUMP_CAVITY_EMISSION_LOWER_SPIN]   = (jpm - 1) * jpm * (a + 1);
		jump_table[JUMP_CAVITY_EMISSION_UPPER_SPIN]   = (jmm + 1) * (jmm + 2) * (a + 1);
		jump_table[JUMP_CAVITY_ABSORPTION_SAME_SPIN]  = (jpm + 1) * jmm * a;
		jump_table[JUMP_CAVITY_ABSORPTION_LOWER_SPIN] = (jmm - 1) * jmm * a;
		jump_table[JUMP_CAVITY_ABSORPTION_UPPER_SPIN] = (jpm + 1) * (jpm + 2) * a;

		// Scale jump table by process rates.
		jump_table[JUMP_PHOTON_ANNIHILATION]  *= PHOTON_LOSS_RATE;
		jump_table[JUMP_DEPHASING_SAME_SPIN]  *= LOCAL_DEPHASING_RATE * same_spin_factor + COLLECTIVE_DEPHASING_RATE;
		jump_table[JUMP_DEPHASING_LOWER_SPIN] *= LOCAL_DEPHASING_RATE * lower_spin_factor;
		jump_table[JUMP_DEPHASING_UPPER_SPIN] *= LOCAL_DEPHASING_RATE * upper_spin_factor;
		jump_table[JUMP_EMISSION_SAME_SPIN]   *= LOCAL_EMISSION_RATE  * same_spin_factor + COLLECTIVE_EMISSION_RATE;
		jump_table[JUMP_EMISSION_LOWER_SPIN]  *= LOCAL_EMISSION_RATE  * lower_spin_factor;
		jump_table[JUMP_EMISSION_UPPER_SPIN]  *= LOCAL_EMISSION_RATE  * upper_spin_factor;
		jump_table[JUMP_PUMPING_SAME_SPIN]    *= LOCAL_PUMPING_RATE   * same_spin_factor + COLLECTIVE_PUMPING_RATE;
		jump_table[JUMP_PUMPING_LOWER_SPIN]   *= LOCAL_PUMPING_RATE   * lower_spin_factor;
		jump_table[JUMP_PUMPING_UPPER_SPIN]   *= LOCAL_PUMPING_RATE   * upper_spin_factor;

		jump_table[JUMP_CAVITY_EMISSION_SAME_SPIN]    *= CAVITY_EMISSION_RATE   * same_spin_factor;
		jump_table[JUMP_CAVITY_EMISSION_LOWER_SPIN]   *= CAVITY_EMISSION_RATE   * lower_spin_factor;
		jump_table[JUMP_CAVITY_EMISSION_UPPER_SPIN]   *= CAVITY_EMISSION_RATE   * upper_spin_factor;
		jump_table[JUMP_CAVITY_ABSORPTION_SAME_SPIN]  *= CAVITY_ABSORPTION_RATE * same_spin_factor;
		jump_table[JUMP_CAVITY_ABSORPTION_LOWER_SPIN] *= CAVITY_ABSORPTION_RATE * lower_spin_factor;
		jump_table[JUMP_CAVITY_ABSORPTION_UPPER_SPIN] *= CAVITY_ABSORPTION_RATE * upper_spin_factor;

		double jump_table_weight = 0;
		for (int i = 0; i < JUMP_COUNT; i += 1) jump_table_weight += jump_table[i];

    double r = random_uniform();
    double dt;

    if (jump_table_weight == 0) dt = 2*SIMULATION_TIME;
    else                        dt = -log(r) / jump_table_weight;

    time += dt;

		// Output expectation values
		while (time >= next_write) {
			OBSERVABLES_CODE;

      write_index += 1;
      next_write = SIMULATION_TIME * ((double)write_index / (OUTPUT_COUNT - 1));

      if (write_index >= OUTPUT_COUNT) break;
		}

    if (time >= SIMULATION_TIME) break;

    // use second independent random variable to choose which jump
    r = random_uniform();
		double total_probability = 0;
		size_t choice = 0;

		for (int i = 0; i < JUMP_COUNT; i += 1) {
			double probability = jump_table[i] / jump_table_weight;
			total_probability += probability;

			if (r < total_probability) {
				break;
			}

			choice += 1;
		}

    // if paired with photon operator, apply and map back to spin operator
    if (JUMP_CAVITY_EMISSION_SAME_SPIN <= choice && choice <= JUMP_CAVITY_EMISSION_UPPER_SPIN) { wave.a += 1; choice -= 6; }
    if (JUMP_CAVITY_ABSORPTION_SAME_SPIN <= choice && choice <= JUMP_CAVITY_ABSORPTION_UPPER_SPIN) { wave.a -= 1; choice -= 6; }

		switch (choice) {
			case JUMP_PHOTON_ANNIHILATION: wave.a -= 1; break;

			case JUMP_DEPHASING_SAME_SPIN:  break;
			case JUMP_DEPHASING_LOWER_SPIN: wave.two_j_sector -= 2; break;
			case JUMP_DEPHASING_UPPER_SPIN: wave.two_j_sector += 2; break;

			case JUMP_EMISSION_SAME_SPIN:  wave.n -= 1; break;
			case JUMP_EMISSION_LOWER_SPIN: wave.n -= 1; wave.two_j_sector -= 2; break;
			case JUMP_EMISSION_UPPER_SPIN: wave.n -= 1; wave.two_j_sector += 2; break;

			case JUMP_PUMPING_SAME_SPIN:  wave.n += 1; break;
			case JUMP_PUMPING_LOWER_SPIN: wave.n += 1; wave.two_j_sector -= 2; break;
			case JUMP_PUMPING_UPPER_SPIN: wave.n += 1; wave.two_j_sector += 2; break;

			case EFFECTIVE_HAMILTONIAN: assert(0 && "unreachable!");
		}

		// update spin sector factors
		J = wave.two_j_sector / 2.0;
	  same_spin_factor  = compute_same_spin_factor(J);
	  lower_spin_factor = compute_lower_spin_factor(J);
	  upper_spin_factor = compute_upper_spin_factor(J);
	}

	int jobs_completed = 1 + atomic_fetch_add(&thread_done_counter, 1);

	double current_real_time = get_time_from_os();
	double average_time_per_trajectory = (current_real_time - start_real_time) / jobs_completed;

	printf(CLEAR_LINE "Simulation %d/%d complete (%.3f s per trajectory)",
		jobs_completed, TRAJECTORY_COUNT, average_time_per_trajectory);
	fflush(stdout); // make sure text is actually written!
}


void *thread_handler(void *arg) {
	size_t thread_index = (size_t) arg;
	size_t simulation_index;

	while ((simulation_index = atomic_fetch_add(&thread_sync_counter, 1)) < TRAJECTORY_COUNT) {
		run_simulation(simulation_index, thread_index);
	}

	return 0;
}


int main() {
	// @todo: code cleanup
	// use the current time to seed the random number generator
	uint64_t salt = 0;
	double t = get_time_from_os();

	static_assert(sizeof(double) == sizeof(uint64_t), "sizeof(double) != sizeof(uint64_t)");
	memcpy(&salt, &t, sizeof(double));

	init_random_state(salt);
	for (int i = 0; i < 20; i += 1) rand64();
	seed_salt = rand64();

	pthread_t thread_handles[THREAD_COUNT] ={0};
	start_real_time = get_time_from_os();

	for (uintptr_t i = 0; i < THREAD_COUNT; i += 1) pthread_create(&thread_handles[i], 0, thread_handler, (void *)i);
	for (uintptr_t i = 0; i < THREAD_COUNT; i += 1) pthread_join(thread_handles[i], 0);

	printf("\n"); // new line after logging in each thread

	// @todo: maybe we should expose results of individual trajectories
	FILE *log = fopen(OUTPUT_FILE, "wb");

	for (int i = 0; i < OUTPUT_COUNT; i += 1) {
		for (int op = 0; op < OBSERVABLES_COUNT; op += 1) {
			double complex expectation_value = 0;

			for (int thread = 0; thread < THREAD_COUNT; thread += 1) {
				expectation_value += expectation[thread][i][op] / TRAJECTORY_COUNT;
			}

			fprintf(log, "%.8g\t%.8g\t", creal(expectation_value), cimag(expectation_value));
		}

		fprintf(log, "\n");
	}

	fclose(log);
}
