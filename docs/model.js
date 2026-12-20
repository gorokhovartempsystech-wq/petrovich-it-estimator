window.ESTIMATION_MODEL = {
  "scope": "public",
  "overall_hours": 52.0,
  "overall_days": 49.0,
  "alpha": 10,
  "groups": [
    {
      "stream": "Направление A",
      "team": "Команда A",
      "band": "1",
      "n": 50,
      "median": 25.5
    },
    {
      "stream": "Направление B",
      "team": "Команда B",
      "band": "2–3",
      "n": 13,
      "median": 86.0
    }
  ],
  "ridge_intercept": 4.01134593500809,
  "ridge_coefficients": {
    "Направление A": -0.9523909255349348,
    "Направление B": -0.30760263870494464
  },
  "examples": [
    {
      "title": "Одна система, знакомая группа",
      "stream": "Направление A",
      "team": "Команда A",
      "systems": "Система 1"
    },
    {
      "title": "Две системы, знакомая группа",
      "stream": "Направление B",
      "team": "Команда B",
      "systems": "Система 1, Система 2"
    },
    {
      "title": "Четыре системы",
      "stream": "Направление A",
      "team": "Команда A",
      "systems": "Система 1, Система 2, Система 3, Система 4"
    },
    {
      "title": "Новое направление",
      "stream": "Новое направление",
      "team": "",
      "systems": ""
    }
  ]
};
