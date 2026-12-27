"""Two forecasts with the same unresolved confirmation event."""

from liquidity_duration.recovery import joint_bounds

origins = {0: (0.25, 0.75), 1: (0.75, 0.25)}
print(joint_bounds("LL?AAL", origins, k=3, H=4))
