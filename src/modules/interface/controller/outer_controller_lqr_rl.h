/**
 * Modes:
 *   0) Original PID outer loop
 *   1) LQR outer loop
 *   2) Frozen RL actor initialized from LQR
 *   3) Active RL actor-critic updated online
 */

#ifndef OUTER_CONTROLLER_LQR_RL_H_
#define OUTER_CONTROLLER_LQR_RL_H_

#include <stdbool.h>
#include <stdint.h>

#include "stabilizer_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define OUTER_RL_W_DIM 21

typedef enum {
  OUTER_CONTROLLER_MODE_PID = 0,
  OUTER_CONTROLLER_MODE_LQR = 1,
  OUTER_CONTROLLER_MODE_RL_FROZEN = 2,
  OUTER_CONTROLLER_MODE_RL_ACTIVE = 3,
} outerControllerMode_t;

typedef struct {
  float error[6];          // [px-pxd, py-pyd, pz-pzd, vx-vxd, vy-vyd, vz-vzd]
  float eDot[6];           // measured error dynamics 

  float phiRad;            // desired roll [rad]
  float thetaRad;          // desired pitch [rad]
  float deltaThrustN;      // thrust correction around hover [N]
  float totalThrustN;      // m*g + deltaThrustN [N]

  float rollDeg;           // desired roll [deg]
  float pitchDeg;          // desired pitch [deg]
  float thrustCmd;         // firmware thrust scale, approximately 0.65535

  float cost;              // quadratic cost
  float hrl;               // Bellman/HJB residual used by active RL
} outerControllerOutput_t;

void outerControllerInit(void);

void outerControllerSetMode(outerControllerMode_t mode);
outerControllerMode_t outerControllerGetMode(void);

void outerControllerSetMaxAngleDeg(float maxAngleDeg);
void outerControllerSetMaxDeltaThrustN(float maxDeltaThrustN);
void outerControllerSetThrustMaxPerMotorN(float thrustMaxPerMotorN);

void outerControllerSetLearningRates(float alphaC, float alphaA);
void outerControllerSetWeightLimit(float weightLimit);

/**
 * Compute outer-loop command for LQR and frozen RL
 */
bool outerControllerCompute(const setpoint_t *setpoint,
                            const state_t *state,
                            outerControllerOutput_t *output);

/**
 * Required for OUTER_CONTROLLER_MODE_RL_ACTIVE
 *
 * For active RL:
 *   e_dot = [
 *      vx - vx_des,
 *      vy - vy_des,
 *      vz - vz_des,
 *      ax_meas,
 *      ay_meas,
 *      az_meas
 *   ]
 *
 * Measured acceleration is assumed to come from
 * sensors->acc in G units. Z gravity is removed as (acc.z - 1) * g (CHECK)
 */
bool outerControllerComputeWithSensors(const setpoint_t *setpoint,
                                       const sensorData_t *sensors,
                                       const state_t *state,
                                       float dt,
                                       outerControllerOutput_t *output);


float outerControllerForceToFirmwareThrust(float totalForceN);

/**
 * Copy current actor (Wa) and critic (Wc) weights for active/frozen RL.
 * wc_out and wa_out must each hold at least OUTER_RL_W_DIM floats.
 */
void outerControllerCopyRlWeights(float *wc_out, float *wa_out);

#ifdef __cplusplus
}
#endif

#endif // OUTER_CONTROLLER_LQR_RL_H_
