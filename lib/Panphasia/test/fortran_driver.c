/* Reference driver for the PANPHASIA cell evaluation of MUSIC2-deep (music2-deep-fast, ext/panphasia/*.o, -O3, no FMA):
 * evaluates adv_panphasia_cell_properties for a block of cells exactly as random_panphasia.cc::fill_grid does (pairs of cells,
 * thread-state caches) and writes the 9 cell properties as Float64, C order [ii][jj][kk][9].
 * usage: pdriver <descriptor> <level_p> <ix_rel> <iy_rel> <iz_rel> <nx> <ny> <nz> <out.bin> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define maxdim 60
#define maxpow (3 * maxdim)
typedef int rand_offset_[5];
typedef struct { int state[133]; int need_fill; int pos; } rand_state_;
typedef struct
{
  int base_state[5], base_lev_start[5][maxdim + 1];
  rand_offset_ poweroffset[maxpow + 1], superjump;
  rand_state_ current_state[maxpow + 2];
  int layer_min, layer_max, indep_field;
  long long xorigin_store[2][2][2], yorigin_store[2][2][2], zorigin_store[2][2][2];
  int lev_common, layer_min_store, layer_max_store;
  long long ix_abs_store, iy_abs_store, iz_abs_store, ix_per_store, iy_per_store, iz_per_store, ix_rel_store, iy_rel_store, iz_rel_store;
  double exp_coeffs[8][8][maxdim + 2];
  long long xcursor[maxdim + 1], ycursor[maxdim + 1], zcursor[maxdim + 1];
  int ixshift[2][2][2], iyshift[2][2][2], izshift[2][2][2];
  double cell_data[9][8];
  int ixh_last, iyh_last, izh_last;
  int init;
  int init_cell_props;
  int init_lecuyer_state;
  long long p_xcursor[62], p_ycursor[62], p_zcursor[62];
} pan_state_;
void adv_panphasia_cell_properties_(pan_state_ *lstate, int *ixcell, int *iycell, int *izcell, int *layer_min, int *layer_max, int *indep_field, double *cell_prop);
void set_phases_and_rel_origin_(pan_state_ *lstate, const char *descriptor, int *lev, long long *ix_rel, long long *iy_rel, long long *iz_rel, int *VERBOSE);
int main(int argc, char **argv)
{
  if (argc != 10) { fprintf(stderr, "usage\n"); return 1; }
  char desc[100]; memset(desc, ' ', 100); memcpy(desc, argv[1], strlen(argv[1]));
  int level_p = atoi(argv[2]);
  long long rel[3] = {atoll(argv[3]), atoll(argv[4]), atoll(argv[5])};
  int n[3] = {atoi(argv[6]), atoi(argv[7]), atoi(argv[8])};
  pan_state_ *ps = calloc(1, sizeof(pan_state_));
  int verb = 0;
  set_phases_and_rel_origin_(ps, desc, &level_p, &rel[0], &rel[1], &rel[2], &verb);
  ps->layer_min = 0; ps->layer_max = level_p; ps->indep_field = 1;
  int odd_x = rel[0] % 2, odd_y = rel[1] % 2, odd_z = rel[2] % 2;
  size_t N = (size_t)n[0] * n[1] * n[2];
  double *out = malloc(N * 9 * sizeof(double));
  for (int i = 0; i < n[0] / 2 + odd_x + 1; ++i)
    for (int j = 0; j < n[1] / 2 + odd_y + 1; ++j)
      for (int k = 0; k < n[2] / 2 + odd_z + 1; ++k)
        for (int ix = 0; ix < 2; ++ix) for (int iy = 0; iy < 2; ++iy) for (int iz = 0; iz < 2; ++iz)
        {
          int ii = 2 * i + ix - odd_x, jj = 2 * j + iy - odd_y, kk = 2 * k + iz - odd_z;
          if (ii >= 0 && ii < n[0] && jj >= 0 && jj < n[1] && kk >= 0 && kk < n[2])
          {
            double cp[9];
            adv_panphasia_cell_properties_(ps, &ii, &jj, &kk, &ps->layer_min, &ps->layer_max, &ps->indep_field, cp);
            memcpy(out + (((size_t)ii * n[1] + jj) * n[2] + kk) * 9, cp, 9 * sizeof(double));
          }
        }
  FILE *f = fopen(argv[9], "wb"); fwrite(out, sizeof(double), N * 9, f); fclose(f);
  return 0;
}
