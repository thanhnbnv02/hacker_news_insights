#!/bin/sh
# Checks a running hn-web: the app is served, the three allowed API calls get through,
# and every other API path or method is stopped by nginx.
#
#   web/nginx/proxy_test.sh http://localhost:8081            # free: no /ask call
#   web/nginx/proxy_test.sh https://hn-web-....run.app --ask # also one real /ask (~$0.001)
#
# Exits non-zero if any check fails. Wake the API first if it may be asleep (~30 s).

set -u
BASE="${1:?usage: proxy_test.sh BASE_URL [--ask]}"
BASE="${BASE%/}"
WITH_ASK="${2:-}"
failures=0

# check NAME EXPECTED_STATUS CURL_ARGS... : compares the HTTP status.
check() {
    name="$1"; expected="$2"; shift 2
    status=$(curl -s -o /dev/null -w '%{http_code}' --max-time 150 "$@")
    if [ "$status" = "$expected" ]; then
        echo "PASS $name ($status)"
    else
        echo "FAIL $name: expected $expected, got $status"
        failures=$((failures + 1))
    fi
}

# header_has NAME PATH PATTERN : the response headers of PATH match PATTERN.
header_has() {
    name="$1"; path="$2"; pattern="$3"
    if curl -s -D - -o /dev/null --max-time 30 "$BASE$path" | grep -qi "$pattern"; then
        echo "PASS $name"
    else
        echo "FAIL $name: no header matching '$pattern' on $path"
        failures=$((failures + 1))
    fi
}

echo "== app"
check "home page" 200 "$BASE/"
check "story deep link falls back to index.html" 200 "$BASE/story/50793379"
check "ask deep link falls back to index.html" 200 "$BASE/ask?q=hello"
check "how-it-works deep link falls back to index.html" 200 "$BASE/how-it-works"
asset=$(curl -s "$BASE/" | grep -o '/assets/[^"]*\.js' | head -1)
if [ -n "$asset" ]; then
    check "built script" 200 "$BASE$asset"
    header_has "script cached for a year" "$asset" 'cache-control: public, max-age=31536000, immutable'
else
    echo "FAIL no /assets/*.js referenced from index.html"
    failures=$((failures + 1))
fi
header_has "index.html is revalidated" "/" 'cache-control: no-cache'
header_has "content security policy" "/" "content-security-policy: default-src 'self'"
header_has "nosniff" "/" 'x-content-type-options: nosniff'

echo "== allowed API calls"
check "GET /api/stories" 200 "$BASE/api/stories"
id=$(curl -s --max-time 150 "$BASE/api/stories" | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4)
if [ -n "$id" ]; then
    check "GET /api/stories/<id>" 200 "$BASE/api/stories/$id"
else
    echo "FAIL could not read a story id from /api/stories"
    failures=$((failures + 1))
fi
check "GET /api/stories/<unknown id> reaches the API's 404" 404 "$BASE/api/stories/not-a-story"
check "POST /api/ask with an empty question reaches the API's 422" 422 \
    -X POST -H 'content-type: application/json' --data '{"question":""}' "$BASE/api/ask"
if [ "$WITH_ASK" = "--ask" ]; then
    check "POST /api/ask answers" 200 \
        -X POST -H 'content-type: application/json' \
        --data '{"question":"Which viral posts are about AI?"}' "$BASE/api/ask"
fi

echo "== blocked by nginx (never reach the API)"
check "POST /api/stories" 405 -X POST "$BASE/api/stories"
check "PUT /api/stories" 405 -X PUT "$BASE/api/stories"
check "DELETE /api/stories" 405 -X DELETE "$BASE/api/stories"
check "DELETE /api/stories/<id>" 405 -X DELETE "$BASE/api/stories/50793379"
check "PATCH /api/stories/<id>" 405 -X PATCH "$BASE/api/stories/50793379"
check "GET /api/ask" 405 "$BASE/api/ask"
check "PUT /api/ask" 405 -X PUT "$BASE/api/ask"
check "GET /api/" 404 "$BASE/api/"
check "GET /api" 404 "$BASE/api"
check "GET /api/docs" 404 "$BASE/api/docs"
check "GET /api/openapi.json" 404 "$BASE/api/openapi.json"
check "GET /api/stories/<id>/extra" 404 "$BASE/api/stories/50793379/extra"
check "GET /api/stories/" 404 "$BASE/api/stories/"
check "oversized /api/ask body" 413 \
    -X POST -H 'content-type: application/json' \
    --data "{\"question\":\"$(head -c 9000 /dev/zero | tr '\0' 'a')\"}" "$BASE/api/ask"

if [ "$failures" -gt 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
