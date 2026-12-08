#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>

/*
 * model_spiking_cat_translated.c
 *
 * C translation of model_spiking_cat_vectorise.py (simulation core).
 *
 * Notes for C beginners:
 * - Arrays are manually allocated with malloc/calloc and freed with free.
 * - There is no NumPy broadcasting; explicit loops are used.
 * - We export key outputs to CSV for analysis/plotting in Python/R.
 */

#define N_CELLS 8
#define VIS_DIM 100
#define T_MS 3000
#define TAU 1
#define N_STEPS (T_MS / TAU)
#define PI 3.14159265358979323846

/* Simple clip helper: equivalent to np.clip(x, lo, hi) for scalar x. */
static inline double clip_scalar(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline double clip_lo(double x, double lo) {
    return x < lo ? lo : x;
}

static inline double clip_hi(double x, double hi) {
    return x > hi ? hi : x;
}

/* Uniform random in [0,1). */
static inline double randu(void) {
    return (double)rand() / ((double)RAND_MAX + 1.0);
}

/* Uniform random in [a,b). */
static inline double rand_uniform(double a, double b) {
    return a + (b - a) * randu();
}

/* Small deterministic PRNG for local seeded sampling (independent of rand()). */
static inline uint32_t lcg_next(uint32_t *state) {
    *state = (*state * 1664525u) + 1013904223u;
    return *state;
}

/* Gaussian random with mean mu and sd sigma (Box-Muller). */
static double randn(double mu, double sigma) {
    if (sigma == 0.0) return mu;
    double u1 = randu();
    double u2 = randu();
    if (u1 < 1e-12) u1 = 1e-12;
    double z0 = sqrt(-2.0 * log(u1)) * cos(2.0 * PI * u2);
    return mu + sigma * z0;
}

typedef struct {
    double x;
    double y;
    int cat;
    int phase; /* 0=train, 1=probe */
} Trial;

typedef struct {
    Trial *base;     /* original dataset */
    Trial *rot90;
    Trial *rot180;
    int n_rows;
} StimSets;

/* Fisher-Yates shuffle for integer array. */
static void shuffle_ints(int *arr, int n) {
    for (int i = n - 1; i > 0; --i) {
        int j = rand() % (i + 1);
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/* Fisher-Yates shuffle using local deterministic seed. */
static void shuffle_ints_seeded(int *arr, int n, uint32_t seed) {
    uint32_t state = seed;
    for (int i = n - 1; i > 0; --i) {
        int j = (int)(lcg_next(&state) % (uint32_t)(i + 1));
        int tmp = arr[i];
        arr[i] = arr[j];
        arr[j] = tmp;
    }
}

/* Generate stimuli like make_stim_cats(). */
static StimSets make_stim_cats(int n_stimuli_per_category) {
    const int n_total = 2 * n_stimuli_per_category;
    const double var = 100.0;
    const double corr = 0.9;
    const double sigma = sqrt(var);

    const double theta = 45.0 * PI / 180.0;
    const double rot00 = cos(theta), rot01 = -sin(theta);
    const double rot10 = sin(theta), rot11 = cos(theta);

    const double meanA_x = 40.0, meanA_y = 60.0;
    const double meanB_x = 60.0, meanB_y = 40.0;

    const double std_major = sigma * sqrt(1.0 + corr);
    const double std_minor = sigma * sqrt(1.0 - corr);

    Trial *base = (Trial *)calloc((size_t)n_total, sizeof(Trial));
    Trial *rot90 = (Trial *)calloc((size_t)n_total, sizeof(Trial));
    Trial *rot180 = (Trial *)calloc((size_t)n_total, sizeof(Trial));

    if (!base || !rot90 || !rot180) {
        fprintf(stderr, "Allocation failed in make_stim_cats\n");
        exit(1);
    }

    /* Sample category A and B in ellipse (3-sigma radius cap). */
    for (int i = 0; i < n_stimuli_per_category; ++i) {
        double r = sqrt(rand_uniform(0.0, 9.0));
        double ang = rand_uniform(0.0, 2.0 * PI);
        double x_scaled = (r * cos(ang)) * std_major;
        double y_scaled = (r * sin(ang)) * std_minor;

        double x = rot00 * x_scaled + rot01 * y_scaled + meanA_x;
        double y = rot10 * x_scaled + rot11 * y_scaled + meanA_y;

        base[i].x = x;
        base[i].y = y;
        base[i].cat = 1;
        base[i].phase = 0;
    }

    for (int i = 0; i < n_stimuli_per_category; ++i) {
        double r = sqrt(rand_uniform(0.0, 9.0));
        double ang = rand_uniform(0.0, 2.0 * PI);
        double x_scaled = (r * cos(ang)) * std_major;
        double y_scaled = (r * sin(ang)) * std_minor;

        double x = rot00 * x_scaled + rot01 * y_scaled + meanB_x;
        double y = rot10 * x_scaled + rot11 * y_scaled + meanB_y;

        int idx = n_stimuli_per_category + i;
        base[idx].x = x;
        base[idx].y = y;
        base[idx].cat = 2;
        base[idx].phase = 0;
    }

    /* Shuffle base rows. */
    int *perm = (int *)malloc((size_t)n_total * sizeof(int));
    Trial *tmp = (Trial *)malloc((size_t)n_total * sizeof(Trial));
    if (!perm || !tmp) {
        fprintf(stderr, "Allocation failed while shuffling\n");
        exit(1);
    }
    for (int i = 0; i < n_total; ++i) perm[i] = i;
    shuffle_ints(perm, n_total);
    for (int i = 0; i < n_total; ++i) tmp[i] = base[perm[i]];
    memcpy(base, tmp, (size_t)n_total * sizeof(Trial));

    /* Build 90 and 180 degree rotated copies around center (50,50). */
    const double t90 = 90.0 * PI / 180.0;
    const double r90_00 = cos(t90), r90_01 = -sin(t90);
    const double r90_10 = sin(t90), r90_11 = cos(t90);

    const double t180 = PI;
    const double r180_00 = cos(t180), r180_01 = -sin(t180);
    const double r180_10 = sin(t180), r180_11 = cos(t180);

    for (int i = 0; i < n_total; ++i) {
        double x0 = base[i].x - 50.0;
        double y0 = base[i].y - 50.0;

        rot90[i] = base[i];
        rot90[i].x = r90_00 * x0 + r90_01 * y0 + 50.0;
        rot90[i].y = r90_10 * x0 + r90_11 * y0 + 50.0;

        rot180[i] = base[i];
        rot180[i].x = r180_00 * x0 + r180_01 * y0 + 50.0;
        rot180[i].y = r180_10 * x0 + r180_11 * y0 + 50.0;
    }

    free(perm);
    free(tmp);

    StimSets out = {base, rot90, rot180, n_total};
    return out;
}

/* Take rows from src by integer index array. */
static Trial *take_rows_by_indices(const Trial *src, const int *indices, int n_sample) {
    Trial *out = (Trial *)malloc((size_t)n_sample * sizeof(Trial));
    if (!out) {
        fprintf(stderr, "Allocation failed in take_rows_by_indices\n");
        exit(1);
    }
    for (int i = 0; i < n_sample; ++i) out[i] = src[indices[i]];
    return out;
}

/* Deterministic sample indices without replacement. */
static int *sample_indices_seeded(int n_src, int n_sample, uint32_t seed) {
    int *idx = (int *)malloc((size_t)n_src * sizeof(int));
    int *sel = (int *)malloc((size_t)n_sample * sizeof(int));
    if (!idx || !sel) {
        fprintf(stderr, "Allocation failed in sample_indices_seeded\n");
        exit(1);
    }
    for (int i = 0; i < n_src; ++i) idx[i] = i;
    shuffle_ints_seeded(idx, n_src, seed);
    for (int i = 0; i < n_sample; ++i) sel[i] = idx[i];
    free(idx);
    return sel;
}

/* Insert probe rows at each onset (reverse order like Python code). */
static Trial *insert_probe_blocks(Trial *train, int n_train, const Trial *probe, int n_probe,
                                  const int *onsets, int n_onsets, int *n_out) {
    Trial *curr = train;
    int curr_n = n_train;

    for (int k = n_onsets - 1; k >= 0; --k) {
        int onset = onsets[k];
        if (onset < 0) onset = 0;
        if (onset > curr_n) onset = curr_n;

        int next_n = curr_n + n_probe;
        Trial *next = (Trial *)malloc((size_t)next_n * sizeof(Trial));
        if (!next) {
            fprintf(stderr, "Allocation failed in insert_probe_blocks\n");
            exit(1);
        }

        memcpy(next, curr, (size_t)onset * sizeof(Trial));
        memcpy(next + onset, probe, (size_t)n_probe * sizeof(Trial));
        for (int i = 0; i < n_probe; ++i) next[onset + i].phase = 1;
        memcpy(next + onset + n_probe, curr + onset, (size_t)(curr_n - onset) * sizeof(Trial));

        free(curr);
        curr = next;
        curr_n = next_n;
    }

    *n_out = curr_n;
    return curr;
}

static void write_trial_csv(const char *fig_label, const Trial *ds, int n_trials,
                            const double *cat, const double *resp, const double *rt,
                            const double *rpe, const double *p, const double *r) {
    char path[256];
    snprintf(path, sizeof(path), "./output/model_spiking_%s_trial_outputs.csv", fig_label);
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Could not open %s\n", path);
        return;
    }

    fprintf(fp, "trial,x,y,cat,phase,resp,rt,rpe,p,r\n");
    for (int t = 0; t < n_trials; ++t) {
        fprintf(fp, "%d,%.10f,%.10f,%.0f,%d,%.0f,%.0f,%.10f,%.10f,%.0f\n",
                t, ds[t].x, ds[t].y, cat[t], ds[t].phase, resp[t], rt[t], rpe[t], p[t], r[t]);
    }
    fclose(fp);
}

static void write_weight_map_csv(const char *fig_label, const char *name, const double *w) {
    char path[256];
    snprintf(path, sizeof(path), "./output/model_spiking_%s_%s.csv", fig_label, name);
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "Could not open %s\n", path);
        return;
    }

    for (int i = 0; i < VIS_DIM; ++i) {
        for (int j = 0; j < VIS_DIM; ++j) {
            int idx = i * VIS_DIM + j;
            fprintf(fp, "%.10f", w[idx]);
            if (j < VIS_DIM - 1) fputc(',', fp);
        }
        fputc('\n', fp);
    }
    fclose(fp);
}

static void simulate_rotation(int rotation,
                              const int *probe_onsets,
                              int n_probe_onsets,
                              int n_probe_trials,
                              int n_trials_requested,
                              int n_simulations,
                              double lesion_mean,
                              double lesion_sd,
                              const int *lesioned_trials,
                              int n_lesioned_trials,
                              const int *lesion_cell_inds,
                              int n_lesion_cells) {
    (void)lesioned_trials;
    (void)n_lesioned_trials;
    (void)lesion_cell_inds;
    (void)n_lesion_cells;

    /* Match Python behavior: each simulate(...) call resets seed to 1. */
    srand(1);

    char fig_label[16];
    snprintf(fig_label, sizeof(fig_label), "%d", rotation);

    StimSets sets = make_stim_cats(n_trials_requested / 2);

    /*
     * Match pandas sample(..., random_state=0):
     * use one deterministic sampled index set and apply it to all rotations.
     */
    int *probe_idx = sample_indices_seeded(sets.n_rows, n_probe_trials, 0u);
    Trial *probe_0 = take_rows_by_indices(sets.base, probe_idx, n_probe_trials);
    Trial *probe_90 = take_rows_by_indices(sets.rot90, probe_idx, n_probe_trials);
    Trial *probe_180 = take_rows_by_indices(sets.rot180, probe_idx, n_probe_trials);
    free(probe_idx);

    Trial *train = (Trial *)malloc((size_t)sets.n_rows * sizeof(Trial));
    if (!train) {
        fprintf(stderr, "Allocation failed for train\n");
        exit(1);
    }
    memcpy(train, sets.base, (size_t)sets.n_rows * sizeof(Trial));

    const Trial *probe = probe_0;
    if (rotation == 90) probe = probe_90;
    if (rotation == 180) probe = probe_180;

    int n_trials = 0;
    Trial *ds = insert_probe_blocks(train, sets.n_rows, probe, n_probe_trials,
                                    probe_onsets, n_probe_onsets, &n_trials);

    /* Learning constants (same as Python file). */
    const double alpha_critic = 0.05;
    const double nmda_thresh = 0.0;

    const double alpha_w_vis_dms = 8e-9;
    const double beta_w_vis_dms = 8e-11;
    const double gamma_w_vis_dms = 0.0;

    const double alpha_w_premotor_dls = 2e-14;
    const double beta_w_premotor_dls = 8e-16;
    const double gamma_w_premotor_dls = 0.0;

    const double alpha_w_vis_premotor = 5e-11 * 0.0;
    const double beta_w_vis_premotor = 5e-11 * 0.0;

    const double alpha_w_premotor_motor = 1e-18 * 0.0;
    const double beta_w_premotor_motor = 1e-18 * 0.0;

    const double vis_amp = 7.0;
    const double vis_sig = 7.0;

    const double psp_amp = 1e5;
    const double psp_decay = 200.0;
    const double resp_thresh = 8e4;

    double izp[N_CELLS][9] = {
        {50, -80, -25, 40, 0.01, -20, -55, 150, 1},
        {50, -80, -25, 40, 0.01, -20, -55, 150, 1},
        {100, -60, -40, 35, 0.03, -2, -50, 100, 0.7},
        {100, -60, -40, 35, 0.03, -2, -50, 100, 0.7},
        {50, -80, -25, 40, 0.01, -20, -55, 150, 1},
        {50, -80, -25, 40, 0.01, -20, -55, 150, 1},
        {100, -60, -40, 35, 0.03, -2, -50, 100, 0.7},
        {100, -60, -40, 35, 0.03, -2, -50, 100, 0.7},
    };

    double C[N_CELLS], vr[N_CELLS], vt[N_CELLS], vpeak[N_CELLS], a[N_CELLS], b[N_CELLS], c[N_CELLS], d[N_CELLS], k[N_CELLS];
    for (int i = 0; i < N_CELLS; ++i) {
        C[i] = izp[i][0];
        vr[i] = izp[i][1];
        vt[i] = izp[i][2];
        vpeak[i] = izp[i][3];
        a[i] = izp[i][4];
        b[i] = izp[i][5];
        c[i] = izp[i][6];
        d[i] = izp[i][7];
        k[i] = izp[i][8];
    }

    /* Trial-level arrays (n_simulations x n_trials). */
    size_t trial_sz = (size_t)n_simulations * (size_t)n_trials;
    double *cat = (double *)calloc(trial_sz, sizeof(double));
    double *resp = (double *)calloc(trial_sz, sizeof(double));
    double *rt = (double *)calloc(trial_sz, sizeof(double));
    double *r = (double *)calloc(trial_sz, sizeof(double));
    double *p = (double *)calloc(trial_sz, sizeof(double));
    double *rpe = (double *)calloc(trial_sz, sizeof(double));

    if (!cat || !resp || !rt || !r || !p || !rpe) {
        fprintf(stderr, "Allocation failed for trial outputs\n");
        exit(1);
    }
    for (size_t i = 0; i < trial_sz; ++i) p[i] = 0.5;

    /* μ and σ arrays: [trial][cell]. */
    double *mu = (double *)malloc((size_t)n_trials * N_CELLS * sizeof(double));
    double *sig = (double *)calloc((size_t)n_trials * N_CELLS, sizeof(double));
    if (!mu || !sig) {
        fprintf(stderr, "Allocation failed for mu/sig\n");
        exit(1);
    }
    for (int t = 0; t < n_trials; ++t) {
        for (int cidx = 0; cidx < N_CELLS; ++cidx) {
            mu[t * N_CELLS + cidx] = 1.0;
            sig[t * N_CELLS + cidx] = 0.0;
        }
        sig[t * N_CELLS + 0] = 1.0;
        sig[t * N_CELLS + 1] = 1.0;
        sig[t * N_CELLS + 4] = 1.0;
        sig[t * N_CELLS + 5] = 1.0;
    }

    /* Optional lesion override (kept for parity with Python signature). */
    if (n_lesioned_trials > 0 && n_lesion_cells > 0) {
        for (int li = 0; li < n_lesioned_trials; ++li) {
            int tr = lesioned_trials[li];
            if (tr < 0 || tr >= n_trials) continue;
            for (int cj = 0; cj < n_lesion_cells; ++cj) {
                int cc = lesion_cell_inds[cj];
                if (cc < 0 || cc >= N_CELLS) continue;
                mu[tr * N_CELLS + cc] = lesion_mean;
                sig[tr * N_CELLS + cc] = lesion_sd;
            }
        }
    }

    /* Per-trial working buffers. */
    double *vis = (double *)calloc((size_t)VIS_DIM * VIS_DIM, sizeof(double));
    double *w_vis_dms_A = (double *)calloc((size_t)VIS_DIM * VIS_DIM, sizeof(double));
    double *w_vis_dms_B = (double *)calloc((size_t)VIS_DIM * VIS_DIM, sizeof(double));
    double *w_vis_pm_A = (double *)calloc((size_t)VIS_DIM * VIS_DIM, sizeof(double));
    double *w_vis_pm_B = (double *)calloc((size_t)VIS_DIM * VIS_DIM, sizeof(double));

    double *I_ext = (double *)calloc((size_t)N_CELLS * N_STEPS, sizeof(double));
    double *I_net = (double *)calloc((size_t)N_CELLS * N_STEPS, sizeof(double));
    double *v = (double *)calloc((size_t)N_CELLS * N_STEPS, sizeof(double));
    double *u = (double *)calloc((size_t)N_CELLS * N_STEPS, sizeof(double));
    double *g = (double *)calloc((size_t)N_CELLS * N_STEPS, sizeof(double));
    double *spike = (double *)calloc((size_t)N_CELLS * N_STEPS, sizeof(double));

    if (!vis || !w_vis_dms_A || !w_vis_dms_B || !w_vis_pm_A || !w_vis_pm_B ||
        !I_ext || !I_net || !v || !u || !g || !spike) {
        fprintf(stderr, "Allocation failed for simulation buffers\n");
        exit(1);
    }

    /* Keep trajectory for scalar synapses only (compact output). */
    double *pm_dls_path = (double *)calloc((size_t)n_trials * 4, sizeof(double));
    double *pm_motor_path = (double *)calloc((size_t)n_trials * 4, sizeof(double));

    for (int sim = 0; sim < n_simulations; ++sim) {
        printf("Simulation %d/%d (%s)\n", sim + 1, n_simulations, fig_label);

        double w[N_CELLS][N_CELLS];
        memset(w, 0, sizeof(w));

        for (int i = 0; i < VIS_DIM * VIS_DIM; ++i) {
            w_vis_dms_A[i] = rand_uniform(0.4, 0.6);
            w_vis_dms_B[i] = rand_uniform(0.4, 0.6);
            w_vis_pm_A[i] = rand_uniform(0.001, 0.01) * 0.0;
            w_vis_pm_B[i] = rand_uniform(0.001, 0.01) * 0.0;
        }

        w[0][2] = 0.04;
        w[1][3] = 0.04;
        w[2][4] = rand_uniform(0.49, 0.51);
        w[2][5] = rand_uniform(0.49, 0.51);
        w[3][4] = rand_uniform(0.49, 0.51);
        w[3][5] = rand_uniform(0.49, 0.51);
        w[4][6] = 0.04;
        w[5][7] = 0.04;

        w[2][6] = rand_uniform(0.001, 0.01) * 0.0;
        w[2][7] = rand_uniform(0.001, 0.01) * 0.0;
        w[3][6] = rand_uniform(0.001, 0.01) * 0.0;
        w[3][7] = rand_uniform(0.001, 0.01) * 0.0;

        w[0][1] = -0.2;
        w[1][0] = -0.2;
        w[2][3] = -0.01 * 0.0;
        w[3][2] = -0.01 * 0.0;
        w[4][5] = -0.5;
        w[5][4] = -0.5;

        for (int trl = 0; trl < n_trials - 1; ++trl) {
            if (trl % 10 == 0) {
                printf("  Trial %d/%d\n", trl, n_trials);
            }

            memset(I_ext, 0, (size_t)N_CELLS * N_STEPS * sizeof(double));
            memset(I_net, 0, (size_t)N_CELLS * N_STEPS * sizeof(double));
            memset(v, 0, (size_t)N_CELLS * N_STEPS * sizeof(double));
            memset(u, 0, (size_t)N_CELLS * N_STEPS * sizeof(double));
            memset(g, 0, (size_t)N_CELLS * N_STEPS * sizeof(double));
            memset(spike, 0, (size_t)N_CELLS * N_STEPS * sizeof(double));

            for (int cidx = 0; cidx < N_CELLS; ++cidx) {
                v[cidx * N_STEPS] = izp[cidx][1];
            }

            cat[sim * n_trials + trl] = ds[trl].cat;

            /* Visual Gaussian input. */
            const double x = ds[trl].x;
            const double y = ds[trl].y;
            const double denom = 2.0 * vis_sig * vis_sig;
            for (int i = 0; i < VIS_DIM; ++i) {
                for (int j = 0; j < VIS_DIM; ++j) {
                    /*
                     * NumPy meshgrid parity:
                     * xg varies along columns (j), yg varies along rows (i).
                     */
                    double dx = (double)j - x;
                    double dy = (double)i - y;
                    vis[i * VIS_DIM + j] = vis_amp * exp(-((dx * dx + dy * dy) / denom));
                }
            }

            double vis_dms_act_A = 0.0;
            double vis_dms_act_B = 0.0;
            double vis_pm_act_A = 0.0;
            double vis_pm_act_B = 0.0;
            for (int idx = 0; idx < VIS_DIM * VIS_DIM; ++idx) {
                vis_dms_act_A += vis[idx] * w_vis_dms_A[idx];
                vis_dms_act_B += vis[idx] * w_vis_dms_B[idx];
                vis_pm_act_A += vis[idx] * w_vis_pm_A[idx];
                vis_pm_act_B += vis[idx] * w_vis_pm_B[idx];
            }

            int t0 = N_STEPS / 3;
            int t1 = 2 * N_STEPS / 3;
            for (int tt = t0; tt < t1; ++tt) {
                I_ext[0 * N_STEPS + tt] = vis_dms_act_A;
                I_ext[1 * N_STEPS + tt] = vis_dms_act_B;
                I_ext[2 * N_STEPS + tt] = vis_pm_act_A;
                I_ext[3 * N_STEPS + tt] = vis_pm_act_B;
            }

            int step_i = 1;
            for (; step_i < N_STEPS; ++step_i) {
                double dt = 1.0;
                int prev = step_i - 1;

                for (int col = 0; col < N_CELLS; ++col) {
                    double sum_in = 0.0;
                    for (int row = 0; row < N_CELLS; ++row) {
                        sum_in += w[row][col] * g[row * N_STEPS + prev];
                    }
                    sum_in -= w[col][col] * g[col * N_STEPS + prev];
                    I_net[col * N_STEPS + prev] = sum_in + I_ext[col * N_STEPS + prev];
                }

                for (int cidx = 0; cidx < N_CELLS; ++cidx) {
                    double noise = randn(mu[trl * N_CELLS + cidx], sig[trl * N_CELLS + cidx]);
                    double v_prev = v[cidx * N_STEPS + prev];
                    double u_prev = u[cidx * N_STEPS + prev];
                    double g_prev = g[cidx * N_STEPS + prev];
                    double s_prev = spike[cidx * N_STEPS + prev];
                    double inet_prev = I_net[cidx * N_STEPS + prev];

                    double dvdt = (k[cidx] * (v_prev - vr[cidx]) * (v_prev - vt[cidx]) - u_prev + inet_prev * noise) / C[cidx];
                    double dudt = a[cidx] * (b[cidx] * (v_prev - vr[cidx]) - u_prev);
                    double dgdt = (-g_prev + psp_amp * s_prev) / psp_decay;

                    double v_new = v_prev + dvdt * dt;
                    double u_new = u_prev + dudt * dt;
                    double g_new = g_prev + dgdt * dt;

                    if (v_new < -100.0) v_new = -100.0;

                    v[cidx * N_STEPS + step_i] = v_new;
                    u[cidx * N_STEPS + step_i] = u_new;
                    g[cidx * N_STEPS + step_i] = g_new;
                }

                for (int cidx = 0; cidx < N_CELLS; ++cidx) {
                    if (v[cidx * N_STEPS + step_i] >= vpeak[cidx]) {
                        v[cidx * N_STEPS + prev] = vpeak[cidx];
                        v[cidx * N_STEPS + step_i] = c[cidx];
                        u[cidx * N_STEPS + step_i] += d[cidx];
                        spike[cidx * N_STEPS + step_i] = 1.0;
                    }
                }

                double g6 = g[6 * N_STEPS + step_i];
                double g7 = g[7 * N_STEPS + step_i];
                if ((g6 - g7) > resp_thresh) {
                    resp[sim * n_trials + trl] = 1.0;
                    rt[sim * n_trials + trl] = (double)step_i;
                    break;
                }
                if ((g7 - g6) > resp_thresh) {
                    resp[sim * n_trials + trl] = 2.0;
                    rt[sim * n_trials + trl] = (double)step_i;
                    break;
                }
            }

            if (rt[sim * n_trials + trl] == 0.0) {
                rt[sim * n_trials + trl] = (double)step_i;
                double g6sum = 0.0, g7sum = 0.0;
                for (int tt = 0; tt < N_STEPS; ++tt) {
                    g6sum += g[6 * N_STEPS + tt];
                    g7sum += g[7 * N_STEPS + tt];
                }
                if (g6sum > g7sum) {
                    resp[sim * n_trials + trl] = 1.0;
                } else if (g7sum > g6sum) {
                    resp[sim * n_trials + trl] = 2.0;
                } else {
                    resp[sim * n_trials + trl] = (randu() < 0.5 ? 1.0 : 2.0);
                }
            }

            r[sim * n_trials + trl] = (cat[sim * n_trials + trl] == resp[sim * n_trials + trl]) ? 1.0 : 0.0;
            rpe[sim * n_trials + trl] = r[sim * n_trials + trl] - p[sim * n_trials + trl];
            p[sim * n_trials + (trl + 1)] = p[sim * n_trials + trl] + alpha_critic * rpe[sim * n_trials + trl];

            double dms_A = 0.0, dms_B = 0.0;
            double pm_A = 0.0, pm_B = 0.0;
            for (int tt = 0; tt < N_STEPS; ++tt) {
                dms_A += g[0 * N_STEPS + tt];
                dms_B += g[1 * N_STEPS + tt];
                pm_A += g[2 * N_STEPS + tt];
                pm_B += g[3 * N_STEPS + tt];
            }

            /* Vectorized vis->dms update translated as full-matrix loops. */
            for (int idx = 0; idx < VIS_DIM * VIS_DIM; ++idx) {
                double pre = vis[idx];
                double rpe_pos = clip_lo(rpe[sim * n_trials + trl], 0.0);
                double rpe_neg = clip_hi(rpe[sim * n_trials + trl], 0.0);

                double postA_pot = clip_lo(dms_A - nmda_thresh, 0.0);
                double postA_dep = clip_lo(nmda_thresh - dms_A, 0.0);
                double wA = w_vis_dms_A[idx];
                double dwA_1 = alpha_w_vis_dms * pre * postA_pot * rpe_pos * (1.0 - wA);
                double dwA_2 = beta_w_vis_dms * pre * postA_pot * rpe_neg * wA;
                double dwA_3 = -gamma_w_vis_dms * pre * postA_dep * wA;
                w_vis_dms_A[idx] = clip_scalar(wA + dwA_1 + dwA_2 + dwA_3, 0.0, 1.0);

                double postB_pot = clip_lo(dms_B - nmda_thresh, 0.0);
                double postB_dep = clip_lo(nmda_thresh - dms_B, 0.0);
                double wB = w_vis_dms_B[idx];
                double dwB_1 = alpha_w_vis_dms * pre * postB_pot * rpe_pos * (1.0 - wB);
                double dwB_2 = beta_w_vis_dms * pre * postB_pot * rpe_neg * wB;
                double dwB_3 = -gamma_w_vis_dms * pre * postB_dep * wB;
                w_vis_dms_B[idx] = clip_scalar(wB + dwB_1 + dwB_2 + dwB_3, 0.0, 1.0);
            }

            /* premotor->dls 3-factor update for 4 synapses. */
            const int syn1[4][2] = {{2, 4}, {2, 5}, {3, 4}, {3, 5}};
            for (int s = 0; s < 4; ++s) {
                int pre_i = syn1[s][0];
                int post_i = syn1[s][1];
                double pre_activity = 0.0;
                double post_activity = 0.0;
                for (int tt = 0; tt < N_STEPS; ++tt) {
                    pre_activity += g[pre_i * N_STEPS + tt];
                    post_activity += g[post_i * N_STEPS + tt];
                }

                double ww = w[pre_i][post_i];
                double dw1 = alpha_w_premotor_dls * pre_activity * clip_lo(post_activity - nmda_thresh, 0.0)
                             * clip_lo(rpe[sim * n_trials + trl], 0.0) * (1.0 - ww);
                double dw2 = beta_w_premotor_dls * pre_activity * clip_lo(post_activity - nmda_thresh, 0.0)
                             * clip_hi(rpe[sim * n_trials + trl], 0.0) * ww;
                double dw3 = -gamma_w_premotor_dls * pre_activity * clip_lo(nmda_thresh - post_activity, 0.0) * ww;
                w[pre_i][post_i] = clip_scalar(ww + dw1 + dw2 + dw3, 0.0, 1.0);
            }

            /* vis->premotor update (faithful to current vectorized Python file). */
            for (int idx = 0; idx < VIS_DIM * VIS_DIM; ++idx) {
                double pre = vis[idx];
                double rpe_pos = clip_lo(rpe[sim * n_trials + trl], 0.0);
                double rpe_neg = clip_hi(rpe[sim * n_trials + trl], 0.0);

                double postA = clip_lo(pm_A - nmda_thresh, 0.0);
                double wA = w_vis_pm_A[idx];
                double dwA_1 = alpha_w_vis_premotor * pre * postA * rpe_pos * (1.0 - wA);
                double dwA_2 = beta_w_vis_premotor * pre * postA * rpe_neg * wA;
                w_vis_pm_A[idx] = clip_scalar(wA + dwA_1 + dwA_2, 0.0, 1.0);

                double postB = clip_lo(pm_B - nmda_thresh, 0.0);
                double wB = w_vis_pm_B[idx];
                double dwB_1 = alpha_w_vis_premotor * pre * postB * rpe_pos * (1.0 - wB);
                double dwB_2 = beta_w_vis_premotor * pre * postB * rpe_neg * wB;
                w_vis_pm_B[idx] = clip_scalar(wB + dwB_1 + dwB_2, 0.0, 1.0);
            }

            /* premotor->motor update for 4 synapses. */
            const int syn2[4][2] = {{2, 6}, {2, 7}, {3, 6}, {3, 7}};
            for (int s = 0; s < 4; ++s) {
                int pre_i = syn2[s][0];
                int post_i = syn2[s][1];
                double pre_activity = 0.0;
                double post_activity = 0.0;
                for (int tt = 0; tt < N_STEPS; ++tt) {
                    pre_activity += g[pre_i * N_STEPS + tt];
                    post_activity += g[post_i * N_STEPS + tt];
                }

                double ww = w[pre_i][post_i];
                double dw1 = alpha_w_premotor_motor * pre_activity * clip_lo(post_activity - nmda_thresh, 0.0) * (1.0 - ww);
                double dw2 = -beta_w_premotor_motor * pre_activity * clip_lo(nmda_thresh - post_activity, 0.0) * ww;
                w[pre_i][post_i] = clip_scalar(ww + dw1 + dw2, 0.0, 1.0);
            }

            pm_dls_path[trl * 4 + 0] = w[2][4];
            pm_dls_path[trl * 4 + 1] = w[2][5];
            pm_dls_path[trl * 4 + 2] = w[3][4];
            pm_dls_path[trl * 4 + 3] = w[3][5];

            pm_motor_path[trl * 4 + 0] = w[2][6];
            pm_motor_path[trl * 4 + 1] = w[2][7];
            pm_motor_path[trl * 4 + 2] = w[3][6];
            pm_motor_path[trl * 4 + 3] = w[3][7];
        }
    }

    /* Export key outputs for downstream plotting/analysis. */
    write_trial_csv(fig_label, ds, n_trials,
                    cat + (size_t)(n_simulations - 1) * n_trials,
                    resp + (size_t)(n_simulations - 1) * n_trials,
                    rt + (size_t)(n_simulations - 1) * n_trials,
                    rpe + (size_t)(n_simulations - 1) * n_trials,
                    p + (size_t)(n_simulations - 1) * n_trials,
                    r + (size_t)(n_simulations - 1) * n_trials);

    write_weight_map_csv(fig_label, "w_vis_dms_A_final", w_vis_dms_A);
    write_weight_map_csv(fig_label, "w_vis_dms_B_final", w_vis_dms_B);
    write_weight_map_csv(fig_label, "w_vis_pm_A_final", w_vis_pm_A);
    write_weight_map_csv(fig_label, "w_vis_pm_B_final", w_vis_pm_B);

    char path[256];
    snprintf(path, sizeof(path), "./output/model_spiking_%s_synapse_paths.csv", fig_label);
    FILE *fp = fopen(path, "w");
    if (fp) {
        fprintf(fp, "trial,w24,w25,w34,w35,w26,w27,w36,w37\n");
        for (int t = 0; t < n_trials; ++t) {
            fprintf(fp, "%d,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f,%.10f\n",
                    t,
                    pm_dls_path[t * 4 + 0], pm_dls_path[t * 4 + 1], pm_dls_path[t * 4 + 2], pm_dls_path[t * 4 + 3],
                    pm_motor_path[t * 4 + 0], pm_motor_path[t * 4 + 1], pm_motor_path[t * 4 + 2], pm_motor_path[t * 4 + 3]);
        }
        fclose(fp);
    }

    free(pm_motor_path);
    free(pm_dls_path);
    free(spike);
    free(g);
    free(u);
    free(v);
    free(I_net);
    free(I_ext);
    free(w_vis_pm_B);
    free(w_vis_pm_A);
    free(w_vis_dms_B);
    free(w_vis_dms_A);
    free(vis);
    free(mu);
    free(sig);
    free(rpe);
    free(p);
    free(r);
    free(rt);
    free(resp);
    free(cat);

    free(ds);
    free(probe_0);
    free(probe_90);
    free(probe_180);
    free(sets.base);
    free(sets.rot90);
    free(sets.rot180);
}

int main(void) {
    /* Create output directory if needed (ignore error if it already exists). */
    mkdir("./output", 0777);

    const int n_simulations = 1;
    const int n_trials = 2000;
    const int probe_onsets[] = {120};
    const int n_probe_trials = 50;

    const double lesion_mean = 0.0;
    const double lesion_sd = 0.0;

    /* Empty lesion sets by default (same as Python file). */
    const int *lesioned_trials = NULL;
    const int *lesion_cell_inds = NULL;
    const int n_lesioned_trials = 0;
    const int n_lesion_cells = 0;

    simulate_rotation(90, probe_onsets, 1, n_probe_trials, n_trials, n_simulations,
                      lesion_mean, lesion_sd,
                      lesioned_trials, n_lesioned_trials,
                      lesion_cell_inds, n_lesion_cells);

    simulate_rotation(180, probe_onsets, 1, n_probe_trials, n_trials, n_simulations,
                      lesion_mean, lesion_sd,
                      lesioned_trials, n_lesioned_trials,
                      lesion_cell_inds, n_lesion_cells);

    printf("Done. Wrote CSV outputs to ./output/.\n");
    return 0;
}
