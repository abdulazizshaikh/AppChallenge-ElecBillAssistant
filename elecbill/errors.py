class BillError(Exception):
    """A problem whose message is safe and useful to show to helpdesk staff."""


class ServiceError(BillError):
    """The Claude API could not be used. Trying again later may work."""
