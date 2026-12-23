#!/usr/bin/env bash
# Single-node Kafka (KRaft) without Docker, same settings as docker-compose.yml.
# For laptops without Docker, and for the fault-tolerance runs (kill -9 the broker).
#
#   KAFKA_HOME=~/kafka_2.13-4.3.2 JAVA_HOME=... scripts/kafka_local.sh start|stop|kill|status|reset
#
# Needs Java 17+ and the Kafka 4.3 binary release (https://kafka.apache.org/downloads).
# Data lives in data/kafka (git-ignored); `reset` deletes it.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KAFKA_HOME="${KAFKA_HOME:-$HOME/.local/opt/kafka_2.13-4.3.2}"
if [ -z "${JAVA_HOME:-}" ] && [ -d "$HOME/.local/opt/jdk21/Contents/Home" ]; then
  export JAVA_HOME="$HOME/.local/opt/jdk21/Contents/Home"
fi
export PATH="${JAVA_HOME:+$JAVA_HOME/bin:}$PATH"
DATA="$ROOT/data/kafka"
CONF="$DATA/server.properties"
LOG="$DATA/server.log"
CLUSTER_ID="4L6g3nShT-eMCtK--X86sw"   # same as docker-compose.yml

pid() { pgrep -f "kafka\.Kafka .*$CONF" || true; }

write_conf() {
  mkdir -p "$DATA/logs"
  cat > "$CONF" <<CONF
process.roles=broker,controller
node.id=1
controller.quorum.bootstrap.servers=localhost:9093
listeners=PLAINTEXT://:9092,CONTROLLER://:9093
advertised.listeners=PLAINTEXT://localhost:9092
controller.listener.names=CONTROLLER
inter.broker.listener.name=PLAINTEXT
log.dirs=$DATA/logs
offsets.topic.replication.factor=1
share.coordinator.state.topic.replication.factor=1
share.coordinator.state.topic.min.isr=1
transaction.state.log.replication.factor=1
transaction.state.log.min.isr=1
group.initial.rebalance.delay.ms=0
auto.create.topics.enable=false
log.retention.hours=72
CONF
}

case "${1:-}" in
  start)
    [ -n "$(pid)" ] && { echo "already running (pid $(pid))"; exit 0; }
    [ -f "$CONF" ] || write_conf
    [ -f "$DATA/logs/meta.properties" ] || "$KAFKA_HOME/bin/kafka-storage.sh" format --standalone -t "$CLUSTER_ID" -c "$CONF" >/dev/null
    nohup "$KAFKA_HOME/bin/kafka-server-start.sh" "$CONF" >"$LOG" 2>&1 &
    for _ in $(seq 1 60); do
      if "$KAFKA_HOME/bin/kafka-broker-api-versions.sh" --bootstrap-server localhost:9092 >/dev/null 2>&1; then
        echo "kafka up on localhost:9092 (pid $(pid))"; exit 0; fi
      sleep 1
    done
    echo "kafka did not start, see $LOG"; exit 1 ;;
  stop)   p=$(pid); [ -n "$p" ] && kill "$p" && echo "stopping $p" || echo "not running" ;;
  kill)   p=$(pid); [ -n "$p" ] && kill -9 "$p" && echo "killed $p (SIGKILL)" || echo "not running" ;;
  status) p=$(pid); [ -n "$p" ] && echo "running (pid $p)" || { echo "not running"; exit 1; } ;;
  reset)  [ -z "$(pid)" ] || { echo "stop it first"; exit 1; }; rm -rf "$DATA"; echo "deleted $DATA" ;;
  *) echo "usage: $0 start|stop|kill|status|reset"; exit 2 ;;
esac
