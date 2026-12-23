class TestSeedPurgesExcludedModels:
    """auto_seed removes matrix entries the current exclusion rules reject."""

    def test_previously_seeded_image_model_purged(self, tmp_path):
        import json

        from dragonlight_router.roles.lifecycle import (
            _load_matrix_raw,
            auto_seed_new_models,
        )

        state = tmp_path
        matrix = {
            "version": 1,
            "default_rank": 20,
            "roles": {
                "coding": [
                    {"model_id": "gemini/models/gemini-3-pro-image", "rank": 20},
                    {"model_id": "groq/llama-3.3-70b-versatile", "rank": 85},
                ],
            },
        }
        (state / "model_role_matrix.json").write_text(json.dumps(matrix))
        (state / "provider_catalog.json").write_text(
            json.dumps(
                {
                    "cached_at": "2026-07-05T00:00:00+00:00",
                    "providers": {},
                }
            )
        )

        auto_seed_new_models(state)

        after = _load_matrix_raw(state)
        coding_ids = [e["model_id"] for e in after["roles"]["coding"]]
        assert "gemini/models/gemini-3-pro-image" not in coding_ids
        assert "groq/llama-3.3-70b-versatile" in coding_ids
