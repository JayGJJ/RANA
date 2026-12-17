"""旧实验命令的名称映射。进入 Hydra 后只使用 RANA 配置名。"""

_KEYS = {
    "model_para.cross_role": "model_para.rdnw",
    "model_para.cross_role_attn_temp": "model_para.rdnw_attn_temp",
    "model_para.cross_role_state_film": "model_para.rdnw_state_film",
    "model_para.cross_role_dropout": "model_para.rdnw_dropout",
    "model_para.rdcp_query_weighting": "model_para.rccp_query_weighting",
    "optim_para.roles_lr_scale": "optim_para.rdnw_lr_scale",
    "optim_para.roles_weight_decay": "optim_para.rdnw_weight_decay",
}


def canonical_args(args):
    # 只改指定参数的名字或枚举值，不对路径、实验备注等做全局替换。
    result = []
    for i, arg in enumerate(args):
        key, sep, value = arg.partition("=")
        if key in ("--config-name", "-cn") and sep:
            value = "rana_baseline" if value == "redeem_config" else value
        elif i and args[i - 1] in ("--config-name", "-cn") and arg == "redeem_config":
            key = "rana_baseline"
        else:
            name = key.lstrip("+~")
            key = key[:len(key) - len(name)] + _KEYS.get(name, name)
            if name == "model_para.prompter_mode":
                value = ",".join("rccp" if v == "rdcp" else v for v in value.split(","))
            elif name == "model_para.model_name" and value == "redeem":
                value = "rana"
        result.append(key + sep + value)
    return result
