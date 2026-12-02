"""Install phys_loss.py into EveNet (run at image build): expose the noised neutrinos and time in the model's neutrino
generation output, and add the physics term to the generation-truth training loss when PHYS_W > 0. Asserts every
anchor so an upstream change fails the build instead of silently skipping the patch."""
import sys

root = sys.argv[1]  # /opt/EveNet-Full


def patch(path, old, new):
    s = open(path).read()
    assert s.count(old) == 1, (path, old[:80], s.count(old))
    open(path, "w").write(s.replace(old, new))


patch(f"{root}/evenet/network/evenet_model.py",
      '''                    "truth": truth_invisible_point_cloud_vector.detach(),
                    "mask": invisible_point_cloud_mask.contiguous()''',
      '''                    "truth": truth_invisible_point_cloud_vector.detach(),
                    "mask": invisible_point_cloud_mask.contiguous(),
                    "noised": locals().get("invisible_point_cloud_noised"),  # phys_patch
                    "time": time,''')
patch(f"{root}/scripts/engine.py",
      '''            if "generation-truth" in loss_head_dict:
                loss_raw["generation-truth"] = loss_head_dict["generation-truth"]''',
      '''            if "generation-truth" in loss_head_dict:
                loss_raw["generation-truth"] = loss_head_dict["generation-truth"]
                import os as _os  # phys_patch: physics prior on x0_hat, training only
                _w = float(_os.environ.get("PHYS_W", "0"))
                _g = outputs["generations"].get("neutrino")
                if _w > 0 and self.training and _g is not None and _g.get("noised") is not None:
                    import phys_loss
                    _pl, _pd = phys_loss.from_engine(self, inputs, batch, _g)
                    loss_raw["generation-truth"] = loss_raw["generation-truth"] + _w * _pl
                    if batch_idx % 50 == 0:
                        print(f"[phys] step {self.current_step} gen {float(loss_head_dict['generation-truth']):.4f} "
                              f"phys {float(_pl):.4f} " + " ".join(f"{k} {float(v):.3f}" for k, v in _pd.items()), flush=True)''')
print("phys_patch ok")
