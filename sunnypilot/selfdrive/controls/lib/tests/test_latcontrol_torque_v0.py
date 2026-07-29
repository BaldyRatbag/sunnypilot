import pytest

from opendbc.car.car_helpers import interfaces
from opendbc.car.toyota.values import CAR as TOYOTA
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.car.helpers import convert_to_capnp
from openpilot.sunnypilot.selfdrive.car import interfaces as sunnypilot_interfaces
from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_v0 import (
  KI,
  KP,
  PRIUS_FRICTION,
  PRIUS_KI,
  PRIUS_KP,
  PRIUS_LAT_ACCEL_FACTOR,
  PRIUS_LAT_ACCEL_OFFSET,
  LatControlTorque,
  limit_torque_rate,
)


DT = 0.01
RATE_UP = 1.0
RATE_DOWN = 5.0 / 3.0


def get_controller(car_name):
  CarInterface = interfaces[car_name]
  CP = CarInterface.get_non_essential_params(car_name)
  CP_SP = CarInterface.get_non_essential_params_sp(CP, car_name)
  CI = CarInterface(CP, CP_SP)
  sunnypilot_interfaces.setup_interfaces(CI)
  return LatControlTorque(CP.as_reader(), convert_to_capnp(CP_SP).as_reader(), CI, DT_CTRL)


@pytest.mark.parametrize("target", [-1.0, 1.0])
def test_torque_rate_limit_windup(target):
  last = 0.0
  for _ in range(25):
    output = limit_torque_rate(target, last, RATE_UP, RATE_DOWN, DT)
    assert abs(output - last) <= RATE_UP * DT + 1e-9
    last = output


@pytest.mark.parametrize("initial", [-0.5, 0.5])
def test_torque_rate_limit_unwind(initial):
  output = limit_torque_rate(0.0, initial, RATE_UP, RATE_DOWN, DT)
  assert abs(output - initial) == pytest.approx(RATE_DOWN * DT)
  assert abs(output) < abs(initial)


def test_torque_rate_limit_reversal():
  last = 0.2
  outputs = []
  for _ in range(20):
    last = limit_torque_rate(-1.0, last, RATE_UP, RATE_DOWN, DT)
    outputs.append(last)

  assert all(abs(current - previous) <= RATE_DOWN * DT + 1e-9 for previous, current in zip([0.2] + outputs[:-1], outputs, strict=True))
  assert outputs[-1] < 0.0


def test_prius_tune_is_stable_and_scoped():
  prius = get_controller(TOYOTA.TOYOTA_PRIUS_TSS2)
  assert prius.prius_smooth_tune
  assert prius.pid._k_p[1][-1] == pytest.approx(PRIUS_KP)
  assert prius.pid._k_i[1][-1] == pytest.approx(PRIUS_KI)

  prius.update_live_torque_params(1.2, -0.5, 0.3)
  assert prius.torque_params.latAccelFactor == pytest.approx(PRIUS_LAT_ACCEL_FACTOR)
  assert prius.torque_params.latAccelOffset == pytest.approx(PRIUS_LAT_ACCEL_OFFSET)
  assert prius.torque_params.friction == pytest.approx(PRIUS_FRICTION)

  rav4 = get_controller(TOYOTA.TOYOTA_RAV4_TSS2)
  assert not rav4.prius_smooth_tune
  assert rav4.pid._k_p[1][-1] == pytest.approx(KP)
  assert rav4.pid._k_i[1][-1] == pytest.approx(KI)
