"""Unit tests for flexllmgen.opt_config module."""

import pytest
import numpy as np

from flexllmgen.opt_config import OptConfig, get_opt_config


class TestOptConfig:
    """Tests for the OptConfig dataclass."""

    def test_default_values(self):
        """Test OptConfig default values."""
        config = OptConfig()
        assert config.name == "opt-125m"
        assert config.num_hidden_layers == 12
        assert config.max_seq_len == 2048
        assert config.hidden_size == 768
        assert config.n_head == 12
        assert config.input_dim == 768
        assert config.ffn_embed_dim == 3072
        assert config.pad == 1
        assert config.activation_fn == 'relu'
        assert config.vocab_size == 50272
        assert config.layer_norm_eps == 0.00001
        assert config.pad_token_id == 1
        assert config.dtype == np.float16

    def test_custom_values(self):
        """Test OptConfig with custom values."""
        config = OptConfig(
            name="custom-model",
            num_hidden_layers=24,
            max_seq_len=4096,
            hidden_size=2048,
            n_head=16,
            input_dim=2048,
            ffn_embed_dim=8192,
        )
        assert config.name == "custom-model"
        assert config.num_hidden_layers == 24
        assert config.max_seq_len == 4096
        assert config.hidden_size == 2048

    def test_config_is_frozen(self):
        """Test that OptConfig is immutable."""
        config = OptConfig()
        with pytest.raises(Exception):  # FrozenInstanceError
            config.name = "new-name"

    def test_model_bytes(self):
        """Test model_bytes calculation."""
        config = OptConfig()
        bytes_size = config.model_bytes()
        assert bytes_size > 0
        # Verify it's a reasonable size for opt-125m (~250MB)
        assert bytes_size > 200 * 1024 * 1024
        assert bytes_size < 500 * 1024 * 1024

    def test_model_bytes_scales_with_layers(self):
        """Test that model_bytes scales with number of layers."""
        config1 = OptConfig(num_hidden_layers=12)
        config2 = OptConfig(num_hidden_layers=24)
        # More layers should mean more bytes
        assert config2.model_bytes() > config1.model_bytes()

    def test_cache_bytes(self):
        """Test cache_bytes calculation."""
        config = OptConfig(num_hidden_layers=12, input_dim=768)
        cache = config.cache_bytes(batch_size=4, seq_len=512)
        # cache = 2 * batch * seq * layers * dim * 2
        expected = 2 * 4 * 512 * 12 * 768 * 2
        assert cache == expected

    def test_cache_bytes_scales_with_batch(self):
        """Test that cache_bytes scales with batch size."""
        config = OptConfig()
        cache1 = config.cache_bytes(batch_size=1, seq_len=512)
        cache2 = config.cache_bytes(batch_size=4, seq_len=512)
        assert cache2 == 4 * cache1

    def test_hidden_bytes(self):
        """Test hidden_bytes calculation."""
        config = OptConfig(input_dim=768)
        hidden = config.hidden_bytes(batch_size=4, seq_len=512)
        # hidden = batch * seq * dim * 2
        expected = 4 * 512 * 768 * 2
        assert hidden == expected


class TestGetOptConfig:
    """Tests for get_opt_config function."""

    def test_opt_125m(self):
        """Test getting OPT-125M config."""
        config = get_opt_config("opt-125m")
        assert config.name == "opt-125m"
        assert config.num_hidden_layers == 12
        assert config.n_head == 12
        assert config.hidden_size == 768

    def test_opt_1_3b(self):
        """Test getting OPT-1.3B config."""
        config = get_opt_config("opt-1.3b")
        assert config.name == "opt-1.3b"
        assert config.num_hidden_layers == 24
        assert config.n_head == 32
        assert config.hidden_size == 2048

    def test_opt_2_7b(self):
        """Test getting OPT-2.7B config."""
        config = get_opt_config("opt-2.7b")
        assert config.name == "opt-2.7b"
        assert config.num_hidden_layers == 32
        assert config.n_head == 32
        assert config.hidden_size == 2560

    def test_opt_6_7b(self):
        """Test getting OPT-6.7B config."""
        config = get_opt_config("opt-6.7b")
        assert config.name == "opt-6.7b"
        assert config.num_hidden_layers == 32
        assert config.hidden_size == 4096

    def test_opt_13b(self):
        """Test getting OPT-13B config."""
        config = get_opt_config("opt-13b")
        assert config.name == "opt-13b"
        assert config.num_hidden_layers == 40
        assert config.n_head == 40
        assert config.hidden_size == 5120

    def test_opt_30b(self):
        """Test getting OPT-30B config."""
        config = get_opt_config("opt-30b")
        assert config.name == "opt-30b"
        assert config.num_hidden_layers == 48
        assert config.n_head == 56
        assert config.hidden_size == 7168

    def test_opt_66b(self):
        """Test getting OPT-66B config."""
        config = get_opt_config("opt-66b")
        assert config.name == "opt-66b"
        assert config.num_hidden_layers == 64
        assert config.n_head == 72
        assert config.hidden_size == 9216

    def test_opt_175b(self):
        """Test getting OPT-175B config."""
        config = get_opt_config("opt-175b")
        assert config.name == "opt-175b"
        assert config.num_hidden_layers == 96
        assert config.n_head == 96
        assert config.hidden_size == 12288

    def test_opt_350m_raises(self):
        """Test that OPT-350M raises NotImplementedError."""
        with pytest.raises(NotImplementedError, match="different architecture"):
            get_opt_config("opt-350m")

    def test_invalid_model_raises(self):
        """Test that invalid model name raises ValueError."""
        with pytest.raises(ValueError, match="Invalid model name"):
            get_opt_config("invalid-model")

    def test_with_facebook_prefix(self):
        """Test getting config with facebook/ prefix."""
        config = get_opt_config("facebook/opt-125m")
        assert config.name == "opt-125m"

    def test_case_insensitive(self):
        """Test that model names are case-insensitive."""
        config1 = get_opt_config("OPT-125M")
        config2 = get_opt_config("opt-125m")
        assert config1.num_hidden_layers == config2.num_hidden_layers

    def test_opt_iml_30b(self):
        """Test getting OPT-IML-30B config (instruction-tuned)."""
        config = get_opt_config("opt-iml-30b")
        # IML models use same architecture as base
        assert config.num_hidden_layers == 48
        assert config.hidden_size == 7168

    def test_opt_iml_max_30b(self):
        """Test getting OPT-IML-MAX-30B config."""
        config = get_opt_config("opt-iml-max-30b")
        assert config.num_hidden_layers == 48
        assert config.hidden_size == 7168

    def test_galactica_30b(self):
        """Test getting Galactica-30B config."""
        config = get_opt_config("galactica-30b")
        assert config.name == "galactica-30b"
        assert config.num_hidden_layers == 48
        assert config.vocab_size == 50000  # Different from OPT

    def test_kwargs_override(self):
        """Test that kwargs can override config values."""
        config = get_opt_config("opt-125m", max_seq_len=4096)
        assert config.max_seq_len == 4096

    def test_ffn_embed_dim_is_4x_hidden(self):
        """Test that FFN embed dim is 4x hidden size."""
        for model in ["opt-125m", "opt-1.3b", "opt-6.7b", "opt-30b"]:
            config = get_opt_config(model)
            assert config.ffn_embed_dim == config.hidden_size * 4

    def test_model_bytes_ordering(self):
        """Test that larger models have more bytes."""
        sizes = []
        for model in ["opt-125m", "opt-1.3b", "opt-6.7b", "opt-30b"]:
            config = get_opt_config(model)
            sizes.append(config.model_bytes())
        # Each subsequent model should be larger
        for i in range(len(sizes) - 1):
            assert sizes[i] < sizes[i + 1]
