# Python Recommender Discord Bot Template

<p align="center">
  <a href="https://github.com/kkrypt0nn/Python-Discord-Bot-Template/blob/main/LICENSE.md"><img src="https://img.shields.io/github/license/kkrypt0nn/Python-Discord-Bot-Template"></a>
  <a href="https://github.com/sai-suvxrna07/recommender_bot/actions/workflows/ci.yml"><img src="https://github.com/sai-suvxrna07/recommender_bot/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

Line coverage on `db`, `scripts`, `limits`, `command_log`, `external_calls`, and `cogs.recommend` was **94.36%** on 1 December 2026 (`python -m pytest --cov-fail-under=80`: 58 passed, 1205 statements, 68 missed).


## Setup


- Clone/Download the repository
  - To clone it and get the updates you can definitely use the command
    `git clone`
- Create a discord bot [here](https://discord.com/developers/applications)
- Get your bot token
- Invite your bot on servers using the following invite:
  https://discord.com/oauth2/authorize?&client_id=YOUR_APPLICATION_ID_HERE&scope=bot+applications.commands&permissions=PERMISSIONS (
  Replace `YOUR_APPLICATION_ID_HERE` with the application ID and replace `PERMISSIONS` with the required permissions
  your bot needs that it can be get at the bottom of a this
  page https://discord.com/developers/applications/YOUR_APPLICATION_ID_HERE/bot)


- Users will need to also create an OpenAI account and create a custom assistant.
  - The OpenAI account can be accessed here:
  https://platform.openai.com/assistants
- We have crafted a prompt that works with the current version of the final repo. The assistant should also be using the **gpt-4-turbo-preview** model when selecting their assistant.
- Below is the prompt we can use for these assistant:

`You are acting as a middle-man type interface between the front end user typing in discord to a discord bot, and the a backend machine learning algorithm that recommends movies. Your job is to listen to what the users are asking and then provide an output in the format with essentially one thing and that is the movie title that they are curious about. If someone asks anything different than whether they would like a movie, ignore and say "I can only provide assistance finding out information about movie recommendations". `

The assistant ID and an OpenAI API key will be required to connect the bot to this recommender program.

## Data

The data used for this template is the MovieLens 100k Dataset. This dataset can be found 
here: https://grouplens.org/datasets/movielens/100k/

The folder labeled ml-100k should be placed in the root of this project directory.

## How to set up

To set up the bot it was made as simple as possible.

### `config.json` file

There is [`config.json`](config.json) file where you can put the
needed things to edit.

Here is an explanation of what everything is:

| Variable                  | What it is                                     |
| ------------------------- | ---------------------------------------------- |
| YOUR_BOT_PREFIX_HERE      | The prefix you want to use for normal commands |
| YOUR_BOT_INVITE_LINK_HERE | The link to invite the bot                     |

### `.env` file

Copy [`.env.example`](.env.example) to `.env` and set the values. The bot refuses to start if `DISCORD_TOKEN`, `OPENAI_API_KEY`, `OPENAI_ASSISTANT_ID`, or `GEMINI_API_KEY` is missing. `YOUTUBE_API_KEY` is read only by `!!trailer`. `DATABASE_URL`, `SUPABASE_URL`, and `SUPABASE_KEY` are listed for the database step and are not read yet.

If an older `.env` uses `OPEN_AI_TOKEN`, `OPEN_AI_ASSISTANT_ID`, or `GENAI_API_KEY`, rename them to `OPENAI_API_KEY`, `OPENAI_ASSISTANT_ID`, and `GEMINI_API_KEY`.

## How to start

Set those variables in `.env`. Do not paste keys into `cogs/recommend.py`.

To start the bot you simply need to launch, either your terminal (Linux, Mac & Windows), or your Command Prompt (
Windows)
.

Before running the bot you will need to install all the requirements with this command:

```
conda env create -f environment.yaml
```
Followed by
```
conda activate recommender_discord_bot
```

After that you can start it with

```
python bot.py
```

> **Note** You may need to replace `python` with `py`, `python3`, `python3.12`, etc. depending on what Python versions you have installed on the machine.

## Purpose

The purpose of the bot is to allow for users to find any movie recommendations, find trailers, and chat with a Google LLM all from the user-interface of discord. The user will simply have to join the server, to find the benefits of a free chatbot. This means users who are struggling to find new movies to their liking and are not sure if the movie will be up to their standards can use this AI and ML model. 

## Usages
- Personalization
  - User Need: Find new movies based on their tastes, preferences, and mood.
  - Bot Functionality: Use AI to analyze the user's interests (e.g., genres, favorite actors, or directors) and provide personalized movie suggestions.
- Discovering Movies Based on Mood or Theme
  - User Need: Find movies that match a specific mood, such as "feel-good," "thrilling," "romantic," or "thought-provoking."
  - Bot Functionality: Recommend movies based on keywords or specific themes, enhancing the user experience by tailoring suggestions to their current mood.
- Finding Movie Trailers
  - User Need: Quickly locate trailers to decide if a movie is appealing.
  - Bot Functionality: Search and share links to movie trailers on platforms like YouTube, offering users a convenient way to preview movies.



## Using The Bot

There are a few custom bot commands that are implemented in this version of the final project. Here I will assume the host has set the command prefix to the prior mentioned '!!'.

- !!add_user
  
  - This command is critical before using any of the add_rating or recommend commands as it provides the model with information about the discord user that is interacting with it.

- !!add_rating
  - This command is used as a way for the users to add ratings to movies they have seen, and enabling the bot to use those ratings to improve the recommendations for the user. Recommendations will be better curated as more ratings are added.

- !!recommend
  - This command is used to actually get a recommendation for a given movie. In this version of the repo, the user can simply write:
  `!!recommend Would I like the movie Titanic?`
  or
  `!!recommend I am curious if I would enjoy the movie Goldeneye`
  
- !!trailer
  - This command gets the trailer for a movie by saying the title:
  `!!trailer The Shawshank Redepemtion`

- !!chat
  - By using the Open Gemini API the user can chat beyond the capabilities of the standard bot, talking directly to the Google LLM. The user can ask questions such as: 
  `!!chat Hey can you suggest some of the best ever horror movies along the lines of IT: Chapter 2`
    - Allowing for the user to use natural speech and ask questions beyond the discord bot itself


  **NOTE:** The current dataset only contains movie information that is generally quite old and outdated. Modern movies will not be available to ask about or recommend at this time. The bot will always try and find the best closest match to a movie that is asked about however we may not always have it in the database and so it may return with a movie name not found.
