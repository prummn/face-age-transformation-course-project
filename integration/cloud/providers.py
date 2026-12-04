"""Public compute choices; selecting a provider never rents a GPU."""
PROVIDERS = {
    'yicloud': {'label': '仪电', 'billing': 'free', 'note': '免费，可能需要排队；仅处理照片时申请一张卡。'},
    'suanjia': {'label': '算家云', 'billing': 'paid', 'note': '付费，仅使用管理员已开机的 GPU；本服务不自动租卡或关机。'},
}


def public_provider(provider):
    return dict(id=provider, **PROVIDERS[provider])
