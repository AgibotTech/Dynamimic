import torch

from supermimic.learners.atomic_optimizer import AtomicOptimizerGroup


def test_rejected_candidate_restores_both_optimizers_and_next_update():
  def setup():
    vector = torch.nn.Parameter(torch.ones(2))
    matrix = torch.nn.Parameter(torch.eye(2))
    adam = torch.optim.Adam([vector], lr=0.01)
    muon = torch.optim.Muon([matrix], lr=0.01)
    return [vector, matrix], AtomicOptimizerGroup([adam, muon], [vector, matrix])

  params, group = setup()
  reference, control = setup()

  def loss(params):
    return sum(p.square().sum() for p in params)

  def assert_equal():
    for live, expected in zip(group._tracked, control._tracked, strict=True):
      torch.testing.assert_close(live, expected, rtol=0, atol=0)

  group.step(loss(params))
  control.step(loss(reference))
  for factor, allowed in [(float("nan"), True), (1., False)]:
    result = group.step(loss(params) * factor, allow_commit=torch.tensor(allowed))
    assert not result["accepted"]
    assert_equal()
  group.optimizers[0].param_groups[0]["lr"] = float("inf")
  result = group.step(loss(params))
  assert result["raw_finite"] and not result["candidate_finite"]
  assert_equal()
  group.optimizers[0].param_groups[0]["lr"] = 0.01
  assert group.step(loss(params))["accepted"]
  control.step(loss(reference))
  assert_equal()
  assert group.rejections.item() == 3 and group.attempts.item() == 5
