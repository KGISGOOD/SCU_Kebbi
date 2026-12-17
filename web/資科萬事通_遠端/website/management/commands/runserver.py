from whitenoise.runserver_nostatic.management.commands.runserver import Command as WhiteNoiseRunserver


class Command(WhiteNoiseRunserver):
    default_port = '2330'
