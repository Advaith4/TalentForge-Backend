from math import ceil
from uuid import uuid4

from redis import Redis

from src.core.auth_throttle import AuthThrottle


# Use the Redis server clock and one atomic operation across API workers.
_CHECK = """
local key = KEYS[1]
local minute_limit = tonumber(ARGV[1])
local hour_limit = tonumber(ARGV[2])
local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local hour_cutoff = now - 3600000
local minute_cutoff = now - 60000
redis.call('ZREMRANGEBYSCORE', key, '-inf', hour_cutoff)
local count = redis.call('ZCARD', key)
if count >= hour_limit then
    local blocking = redis.call('ZRANGE', key, count - hour_limit, count - hour_limit, 'WITHSCORES')
    return {tonumber(blocking[2]) - hour_cutoff, hour_limit}
end
local minute_count = redis.call('ZCOUNT', key, '(' .. minute_cutoff, '+inf')
if minute_count >= minute_limit then
    local blocking = redis.call('ZRANGE', key, count - minute_limit, count - minute_limit, 'WITHSCORES')
    return {tonumber(blocking[2]) - minute_cutoff, minute_limit}
end
redis.call('ZADD', key, now, ARGV[3])
redis.call('PEXPIRE', key, 3600000)
return {0, 0}
"""


def check_shared_limit(client: Redis, key: str, throttle: AuthThrottle, *, namespace: str = "ai-rate") -> None:
    milliseconds, limit = client.eval(
        _CHECK, 1, f"talentforge:{namespace}:v1:{key}",
        throttle.per_minute, throttle.per_hour, uuid4().hex,
    )
    if milliseconds:
        AuthThrottle.reject(ceil(milliseconds / 1000), limit, throttle.message)
