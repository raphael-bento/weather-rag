"""The indexer must keep running when an offset commit fails (lost group membership)."""
from confluent_kafka import KafkaError, KafkaException

from weather_rag.indexer import _commit


class FakeConsumer:
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    def commit(self, asynchronous=True):
        self.calls += 1
        if self.error is not None:
            raise KafkaException(KafkaError(self.error))


def test_commit_ok():
    c = FakeConsumer()
    assert _commit(c) is True and c.calls == 1


def test_assignment_lost_is_not_fatal():
    # what happened in the benchmark after the laptop slept for 4.5 min mid-batch
    assert _commit(FakeConsumer(KafkaError._ASSIGNMENT_LOST)) is False


def test_coordinator_unavailable_is_not_fatal():
    assert _commit(FakeConsumer(KafkaError.COORDINATOR_NOT_AVAILABLE)) is False


def test_nothing_to_commit_is_fine():
    assert _commit(FakeConsumer(KafkaError._NO_OFFSET)) is True
