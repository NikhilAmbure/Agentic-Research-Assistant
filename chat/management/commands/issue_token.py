from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand
from rest_framework.authtoken.models import Token


class Command(BaseCommand):
    help = "Create a user if missing and print their DRF API token."

    def add_arguments(self, parser):
        parser.add_argument("username", type=str, help="Username to issue a token for.")

    def handle(self, *args, **options):
        User = get_user_model()
        user, _ = User.objects.get_or_create(username=options["username"])
        token, _ = Token.objects.get_or_create(user=user)
        self.stdout.write(token.key)
