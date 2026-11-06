"""Python agents that can play MicroRTS through main.play(). Import new agents here so `from agents import X` works."""
from agents.base import ACTION_SPLITS, Agent  # The abstract base class and shared action layout
from agents.java_bot import JavaBotAgent  # Lets a Java bot play player 0 against a Python agent
from agents.random_agent import RandomAgent  # Uniformly random legal actions
from agents.controller_agent import Controller, ControllerAgent, Intent
