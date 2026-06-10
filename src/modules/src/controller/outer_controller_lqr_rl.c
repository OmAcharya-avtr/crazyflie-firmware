/**
 *   - yaw is approximately constant/zero
 *   - thrust is computed in Newtons, then converted to firmware scale
 *   - original attitude/rate PID remains untouched
 *   - active RL uses measured acceleration for e_dot
 */

#include "outer_controller_lqr_rl.h"

#include <math.h>
#include <string.h>

#define OUTER_STATE_DIM 6
#define OUTER_INPUT_DIM 3
#define OUTER_MASS_KG_DEFAULT        0.034f   /* match SIL np backend mass [kg] */
#define OUTER_GRAVITY_DEFAULT        9.81f
#define OUTER_MAX_ANGLE_DEG_DEFAULT  40.0f
#define OUTER_MAX_DELTA_T_N_DEFAULT  0.25f
#define OUTER_THRUST_MAX_N_DEFAULT   0.0855f  /* per-motor N scale: 0.088 @ 0.035 kg */

#define OUTER_ALPHA_C_DEFAULT        0.01f
#define OUTER_ALPHA_A_DEFAULT        0.005f
#define OUTER_WEIGHT_LIMIT_DEFAULT   1000.0f

#define OUTER_UINT16_MAX_F           65535.0f
#define OUTER_DEG_TO_RAD             0.017453292519943295f
#define OUTER_RAD_TO_DEG             57.29577951308232f

/**
 * LQR gain generated offline from: 0.017453292519943295f 0.88f 0.2f
 * Q = diag([10, 10, 10, 1, 1, 1])
 * R = diag([10, 10, 1])
 * u = -K e, u = [phi_des, theta_des, delta_T]^T
 */
static const float outerLqrK[OUTER_INPUT_DIM][OUTER_STATE_DIM] = {
  {0.0f, -1.0f, 0.0f, 0.0f, -0.551247311f, 0.0f},
  {1.0f, 0.0f, 0.0f, 0.551247311f, 0.0f, 0.0f},
  {0.0f, 0.0f, 3.16227766f, 0.0f, 0.0f, 1.10515132f}
};

/**
 * Frozen RL actor/critic weights generated from Riccati matrix S.
 */
static const float outerRlWInitial[OUTER_RL_W_DIM] = {
  5.51247311f,
  0.0f,
  5.51247311f,
  0.0f,
  0.0f,
  3.49479532f,
  2.03873598f,
  0.0f,
  0.0f,
  0.561923865f,
  0.0f,
  2.03873598f,
  0.0f,
  0.0f,
  0.561923865f,
  0.0f,
  0.0f,
  0.221359436f,
  0.0f,
  0.0f,
  0.0386802961f
};

static outerControllerMode_t currentMode = OUTER_CONTROLLER_MODE_PID;

static float massKg = OUTER_MASS_KG_DEFAULT;
static float gravity = OUTER_GRAVITY_DEFAULT;
static float maxAngleRad = OUTER_MAX_ANGLE_DEG_DEFAULT * OUTER_DEG_TO_RAD;
static float maxDeltaThrustN = OUTER_MAX_DELTA_T_N_DEFAULT;
static float thrustMaxPerMotorN = OUTER_THRUST_MAX_N_DEFAULT;

static float alphaC = OUTER_ALPHA_C_DEFAULT;
static float alphaA = OUTER_ALPHA_A_DEFAULT;
static float weightLimit = OUTER_WEIGHT_LIMIT_DEFAULT;

/**
 * RL weights:
 *   Wc: critic
 *   Wa: actor
 *
 * For frozen RL, Wa stays equal to the LQR-initialized value.
 * For active RL, Wc and Wa are updated online.
 */
static float Wc[OUTER_RL_W_DIM];
static float Wa[OUTER_RL_W_DIM];

static float constrainFloat(float value, float minValue, float maxValue)
{
  if (value < minValue) {
    return minValue;
  }

  if (value > maxValue) {
    return maxValue;
  }

  return value;
}

static bool isFiniteFloat(float x)
{
  return isfinite(x);
}

static void buildTrackingError(const setpoint_t *setpoint,
                               const state_t *state,
                               float error[OUTER_STATE_DIM])
{
  error[0] = state->position.x - setpoint->position.x;
  error[1] = state->position.y - setpoint->position.y;
  error[2] = state->position.z - setpoint->position.z;

  error[3] = state->velocity.x - setpoint->velocity.x;
  error[4] = state->velocity.y - setpoint->velocity.y;
  error[5] = state->velocity.z - setpoint->velocity.z;
}

static void buildMeasuredErrorDynamics(const setpoint_t *setpoint,
                                       const sensorData_t *sensors,
                                       const state_t *state,
                                       float eDot[OUTER_STATE_DIM])
{
  /**
   * First three components:
   *   d/dt(position error) = velocity error
   */
  eDot[0] = state->velocity.x - setpoint->velocity.x;
  eDot[1] = state->velocity.y - setpoint->velocity.y;
  eDot[2] = state->velocity.z - setpoint->velocity.z;

  /**
   * Last three components:
   *   d/dt(velocity error) = measured acceleration - desired acceleration
   * sensors->acc is assumed to be in G units (CHECK)
   */
  eDot[3] = sensors->acc.x * gravity;
  eDot[4] = sensors->acc.y * gravity;
  eDot[5] = (sensors->acc.z - 1.0f) * gravity;
}

float outerControllerForceToFirmwareThrust(float totalForceN)
{
  totalForceN = constrainFloat(totalForceN, 0.0f, 4.0f * thrustMaxPerMotorN);

  const float forcePerMotorN = totalForceN / 4.0f;
  const float thrustCmd = (forcePerMotorN / thrustMaxPerMotorN) * OUTER_UINT16_MAX_F;

  return constrainFloat(thrustCmd, 0.0f, OUTER_UINT16_MAX_F);
}

static float computeDebugCost(const float error[OUTER_STATE_DIM],
                              const float u[OUTER_INPUT_DIM])
{
  float cost = 0.0f;

  cost += 10.0f * error[0] * error[0];
  cost += 10.0f * error[1] * error[1];
  cost += 10.0f * error[2] * error[2];
  cost +=  1.0f * error[3] * error[3];
  cost +=  1.0f * error[4] * error[4];
  cost +=  1.0f * error[5] * error[5];

  cost += 10.0f * u[0] * u[0];
  cost += 10.0f * u[1] * u[1];
  cost +=  1.0f * u[2] * u[2];

  return cost;
}

static void fillOutputFromRawU(const float error[OUTER_STATE_DIM],
                               float rawPhiRad,
                               float rawThetaRad,
                               float rawDeltaThrustN,
                               outerControllerOutput_t *output)
{
  const float phiRad = constrainFloat(rawPhiRad, -maxAngleRad, maxAngleRad);
  const float thetaRad = constrainFloat(rawThetaRad, -maxAngleRad, maxAngleRad);
  const float deltaThrustN = constrainFloat(rawDeltaThrustN,
                                            -maxDeltaThrustN,
                                            maxDeltaThrustN);

  float totalThrustN = massKg * gravity + deltaThrustN;
  totalThrustN = fmaxf(0.0f, totalThrustN);

  memcpy(output->error, error, sizeof(float) * OUTER_STATE_DIM);

  output->phiRad = phiRad;
  output->thetaRad = thetaRad;
  output->deltaThrustN = deltaThrustN;
  output->totalThrustN = totalThrustN;

  output->rollDeg = phiRad * OUTER_RAD_TO_DEG;
  output->pitchDeg = -thetaRad * OUTER_RAD_TO_DEG;
  output->thrustCmd = outerControllerForceToFirmwareThrust(totalThrustN);

  const float u[OUTER_INPUT_DIM] = {phiRad, thetaRad, deltaThrustN};
  output->cost = computeDebugCost(error, u);
}

static void computeLqr(const float error[OUTER_STATE_DIM],
                       outerControllerOutput_t *output)
{
  float rawU[OUTER_INPUT_DIM] = {0.0f, 0.0f, 0.0f};

  for (int i = 0; i < OUTER_INPUT_DIM; i++) {
    for (int j = 0; j < OUTER_STATE_DIM; j++) {
      rawU[i] -= outerLqrK[i][j] * error[j];
    }
  }

  fillOutputFromRawU(error, rawU[0], rawU[1], rawU[2], output);
}

static void computeQuadraticValueGradient(const float x[OUTER_STATE_DIM],
                                          const float W[OUTER_RL_W_DIM],
                                          float gradV[OUTER_STATE_DIM])
{
  for (int k = 0; k < OUTER_STATE_DIM; k++) {
    gradV[k] = 0.0f;
  }

  int row = 0;

  for (int i = 0; i < OUTER_STATE_DIM; i++) {
    for (int j = 0; j <= i; j++) {
      const float w = W[row];

      if (i == j) {
        gradV[i] += 2.0f * x[i] * w;
      } else {
        gradV[i] += x[j] * w;
        gradV[j] += x[i] * w;
      }

      row++;
    }
  }
}

static void computeActorRawU(const float error[OUTER_STATE_DIM],
                             const float actorWeights[OUTER_RL_W_DIM],
                             float rawU[OUTER_INPUT_DIM])
{
  /**
   * raw_u = -0.5 * inv(R) * B.T * dphix.T * W_a
   */
  float gradV[OUTER_STATE_DIM];
  computeQuadraticValueGradient(error, actorWeights, gradV);

  const float btGrad0 = -gravity * gradV[4];
  const float btGrad1 =  gravity * gradV[3];
  const float btGrad2 = (1.0f / massKg) * gradV[5];

  rawU[0] = -0.5f * (1.0f / 10.0f) * btGrad0;
  rawU[1] = -0.5f * (1.0f / 10.0f) * btGrad1;
  rawU[2] = -0.5f * btGrad2;
}

static void computeRlFrozen(const float error[OUTER_STATE_DIM],
                            outerControllerOutput_t *output)
{
  float rawU[OUTER_INPUT_DIM];
  computeActorRawU(error, Wa, rawU);
  fillOutputFromRawU(error, rawU[0], rawU[1], rawU[2], output);
}

static void computeDphiTimesVector(const float x[OUTER_STATE_DIM],
                                   const float v[OUTER_STATE_DIM],
                                   float result[OUTER_RL_W_DIM])
{
  /**
   * result = dphix(x) * v
   */
  int row = 0;

  for (int i = 0; i < OUTER_STATE_DIM; i++) {
    for (int j = 0; j <= i; j++) {
      if (i == j) {
        result[row] = 2.0f * x[i] * v[i];
      } else {
        result[row] = v[i] * x[j] + x[i] * v[j];
      }

      row++;
    }
  }
}

static void computeDActorTimesVector(const float x[OUTER_STATE_DIM],
                                     const float vectorIn[OUTER_RL_W_DIM],
                                     float vectorOut[OUTER_RL_W_DIM])
{
  /**
   * vectorOut = D_actor * vectorIn
   * D_actor = dphix * B * inv(R) * B.T * dphix.T
   */
  float tempState[OUTER_STATE_DIM];
  float mTemp[OUTER_STATE_DIM];

  computeQuadraticValueGradient(x, vectorIn, tempState);

  for (int i = 0; i < OUTER_STATE_DIM; i++) {
    mTemp[i] = 0.0f;
  }

  mTemp[3] = (gravity * gravity / 10.0f) * tempState[3];
  mTemp[4] = (gravity * gravity / 10.0f) * tempState[4];
  mTemp[5] = ((1.0f / massKg) * (1.0f / massKg)) * tempState[5];

  computeDphiTimesVector(x, mTemp, vectorOut);
}

static void clampWeights(float W[OUTER_RL_W_DIM])
{
  for (int i = 0; i < OUTER_RL_W_DIM; i++) {
    if (!isFiniteFloat(W[i])) {
      W[i] = outerRlWInitial[i];
    } else {
      W[i] = constrainFloat(W[i], -weightLimit, weightLimit);
    }
  }
}

static void updateActiveRlWeights(const float error[OUTER_STATE_DIM],
                                  const float eDot[OUTER_STATE_DIM],
                                  float cost,
                                  float dt,
                                  outerControllerOutput_t *output)
{
  /**
   *   sigma = dphix(error) * e_dot_measured
   */
  float sigma[OUTER_RL_W_DIM];
  computeDphiTimesVector(error, eDot, sigma);

  float sigmaNorm2 = 0.0f;
  float sigmaT_Wc = 0.0f;

  for (int i = 0; i < OUTER_RL_W_DIM; i++) {
    sigmaNorm2 += sigma[i] * sigma[i];
    sigmaT_Wc += sigma[i] * Wc[i];
  }

  const float ms = sigmaNorm2 + 1.0f;
  const float invMs2 = 1.0f / (ms * ms);
  const float hrl = cost + sigmaT_Wc;

  output->hrl = hrl;
  memcpy(output->eDot, eDot, sizeof(float) * OUTER_STATE_DIM);

  if (dt <= 0.0f || !isFiniteFloat(hrl)) {
    return;
  }

  float mvec[OUTER_RL_W_DIM];
  float criticDelta[OUTER_RL_W_DIM];
  float actorDiff[OUTER_RL_W_DIM];
  float D_actorDiff[OUTER_RL_W_DIM];
  float D_actorWa[OUTER_RL_W_DIM];

  float mvecT_Wc = 0.0f;

  for (int i = 0; i < OUTER_RL_W_DIM; i++) {
    mvec[i] = sigma[i] * invMs2;
    mvecT_Wc += mvec[i] * Wc[i];

    criticDelta[i] = -alphaC * mvec[i] * hrl;
    actorDiff[i] = Wa[i] - Wc[i];
  }

  computeDActorTimesVector(error, actorDiff, D_actorDiff);
  computeDActorTimesVector(error, Wa, D_actorWa);

  for (int i = 0; i < OUTER_RL_W_DIM; i++) {
    const float actorDelta =
      -alphaA * (0.5f * D_actorDiff[i] - 0.25f * D_actorWa[i] * mvecT_Wc);

    Wc[i] += dt * criticDelta[i];
    Wa[i] += dt * actorDelta;
  }

  clampWeights(Wc);
  clampWeights(Wa);
}

static void computeRlActive(const float error[OUTER_STATE_DIM],
                            const float eDot[OUTER_STATE_DIM],
                            float dt,
                            outerControllerOutput_t *output)
{
  /**
   * 1) Compute command from current actor Wa
   * 2) Fill output and cost
   * 3) Update Wc and Wa using measured e_dot
   */
  float rawU[OUTER_INPUT_DIM];
  computeActorRawU(error, Wa, rawU);
  fillOutputFromRawU(error, rawU[0], rawU[1], rawU[2], output);

  updateActiveRlWeights(error, eDot, output->cost, dt, output);
}

void outerControllerInit(void)
{
  memcpy(Wc, outerRlWInitial, sizeof(float) * OUTER_RL_W_DIM);
  memcpy(Wa, outerRlWInitial, sizeof(float) * OUTER_RL_W_DIM);

  currentMode = OUTER_CONTROLLER_MODE_PID;

  massKg = OUTER_MASS_KG_DEFAULT;
  gravity = OUTER_GRAVITY_DEFAULT;
  maxAngleRad = OUTER_MAX_ANGLE_DEG_DEFAULT * OUTER_DEG_TO_RAD;
  maxDeltaThrustN = OUTER_MAX_DELTA_T_N_DEFAULT;
  thrustMaxPerMotorN = OUTER_THRUST_MAX_N_DEFAULT;

  alphaC = OUTER_ALPHA_C_DEFAULT;
  alphaA = OUTER_ALPHA_A_DEFAULT;
  weightLimit = OUTER_WEIGHT_LIMIT_DEFAULT;
}

void outerControllerSetMode(outerControllerMode_t mode)
{
  currentMode = mode;
}

outerControllerMode_t outerControllerGetMode(void)
{
  return currentMode;
}

void outerControllerSetMaxAngleDeg(float maxAngleDeg)
{
  maxAngleRad = fabsf(maxAngleDeg) * OUTER_DEG_TO_RAD;
}

void outerControllerSetMaxDeltaThrustN(float maxDeltaThrust)
{
  maxDeltaThrustN = fabsf(maxDeltaThrust);
}

void outerControllerSetThrustMaxPerMotorN(float thrustMaxN)
{
  if (thrustMaxN > 0.0f) {
    thrustMaxPerMotorN = thrustMaxN;
  }
}

void outerControllerSetLearningRates(float alphaCNew, float alphaANew)
{
  alphaC = fmaxf(0.0f, alphaCNew);
  alphaA = fmaxf(0.0f, alphaANew);
}

void outerControllerSetWeightLimit(float weightLimitNew)
{
  if (weightLimitNew > 0.0f) {
    weightLimit = weightLimitNew;
  }
}

void outerControllerCopyRlWeights(float *wc_out, float *wa_out)
{
  if (wc_out != 0) {
    memcpy(wc_out, Wc, sizeof(float) * OUTER_RL_W_DIM);
  }

  if (wa_out != 0) {
    memcpy(wa_out, Wa, sizeof(float) * OUTER_RL_W_DIM);
  }
}

bool outerControllerCompute(const setpoint_t *setpoint,
                            const state_t *state,
                            outerControllerOutput_t *output)
{
  if (setpoint == 0 || state == 0 || output == 0) {
    return false;
  }

  if (currentMode == OUTER_CONTROLLER_MODE_PID ||
      currentMode == OUTER_CONTROLLER_MODE_RL_ACTIVE) {
    return false;
  }

  memset(output, 0, sizeof(*output));

  float error[OUTER_STATE_DIM];
  buildTrackingError(setpoint, state, error);

  if (currentMode == OUTER_CONTROLLER_MODE_LQR) {
    computeLqr(error, output);
    return true;
  }

  if (currentMode == OUTER_CONTROLLER_MODE_RL_FROZEN) {
    computeRlFrozen(error, output);
    return true;
  }

  return false;
}

bool outerControllerComputeWithSensors(const setpoint_t *setpoint,
                                       const sensorData_t *sensors,
                                       const state_t *state,
                                       float dt,
                                       outerControllerOutput_t *output)
{
  if (setpoint == 0 || sensors == 0 || state == 0 || output == 0) {
    return false;
  }

  if (currentMode == OUTER_CONTROLLER_MODE_PID) {
    return false;
  }

  memset(output, 0, sizeof(*output));

  float error[OUTER_STATE_DIM];
  buildTrackingError(setpoint, state, error);

  if (currentMode == OUTER_CONTROLLER_MODE_LQR) {
    computeLqr(error, output);
    return true;
  }

  if (currentMode == OUTER_CONTROLLER_MODE_RL_FROZEN) {
    computeRlFrozen(error, output);
    return true;
  }

  if (currentMode == OUTER_CONTROLLER_MODE_RL_ACTIVE) {
    float eDot[OUTER_STATE_DIM];
    buildMeasuredErrorDynamics(setpoint, sensors, state, eDot);
    computeRlActive(error, eDot, dt, output);
    return true;
  }

  return false;
}
