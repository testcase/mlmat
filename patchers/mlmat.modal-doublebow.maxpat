{
 "patcher": {
  "fileversion": 1,
  "appversion": {
   "major": 9,
   "minor": 2,
   "revision": 1,
   "architecture": "x64",
   "modernui": 1
  },
  "classnamespace": "box",
  "rect": [
   100.0,
   100.0,
   1150.0,
   820.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal double bow test",
  "digest": "Two bows on one string, three pickups.",
  "autosave": 0,
  "boxes": [
   {
    "box": {
     "maxclass": "button",
     "id": "obj-bang",
     "patching_rect": [
      40,
      60,
      24,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dec",
     "patching_rect": [
      40,
      100,
      560,
      22
     ],
     "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.05 @dampbeta 0.25",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-modal",
     "patching_rect": [
      40,
      160,
      560,
      22
     ],
     "text": "mlmat.modal~ 3 @gain 10000 @exciters \"bow bow\"",
     "numinlets": 3,
     "numoutlets": 3,
     "outlettype": [
      "signal",
      "signal",
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-b2-stop",
     "patching_rect": [
      40,
      390,
      190,
      22
     ],
     "text": "ex 2 type off",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "slider",
     "id": "obj-s-speed2",
     "patching_rect": [
      300,
      250,
      140,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "floatoutput": 1,
     "size": 0.2
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-speed2",
     "patching_rect": [
      300,
      280,
      140,
      22
     ],
     "text": "ex 2 speed $1",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "slider",
     "id": "obj-s-press2",
     "patching_rect": [
      470,
      250,
      140,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "floatoutput": 1,
     "size": 1.0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-press2",
     "patching_rect": [
      470,
      280,
      140,
      22
     ],
     "text": "ex 2 pressure $1",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "slider",
     "id": "obj-s-pos2",
     "patching_rect": [
      640,
      250,
      140,
      24
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "floatoutput": 1,
     "size": 1.0
    }
   },
   {
    "box": {
     "maxclass": "message",
     "id": "obj-m-pos2",
     "patching_rect": [
      640,
      280,
      140,
      22
     ],
     "text": "ex 2 pos $1 0.5",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gain1",
     "patching_rect": [
      340,
      520,
      60,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gain2",
     "patching_rect": [
      420,
      520,
      60,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-gain3",
     "patching_rect": [
      500,
      520,
      60,
      22
     ],
     "text": "gain~",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ]
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-dac",
     "patching_rect": [
      600,
      620,
      60,
      22
     ],
     "text": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "outlettype": []
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-b2",
     "patching_rect": [
      40,
      232,
      250,
      15
     ],
     "text": "start / place bow 2 (slot 2)",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-speed2",
     "patching_rect": [
      300,
      232,
      140,
      15
     ],
     "text": "bow 2 speed (m/s)",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-press2",
     "patching_rect": [
      470,
      232,
      140,
      15
     ],
     "text": "bow 2 pressure (N)",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-pos2",
     "patching_rect": [
      640,
      232,
      140,
      15
     ],
     "text": "bow 2 position",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-lbl",
     "patching_rect": [
      40,
      20,
      820,
      60
     ],
     "text": "The double bow: TWO bows on one string -- object 1 at 0.3 (@exciters bow), object 2 at 0.72 (the second bow via @exciters -- the exciters are a list (@exciters), each configured by the ex message). Three pickups: the bridge, under each bow (pickup 3 is placed by the message). Sliders drive object 2's speed/pressure/position through the ex message.",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "id": "obj-exmigrate-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      40.0,
      60.0,
      22.0
     ],
     "outlettype": [
      "bang"
     ],
     "text": "loadbang"
    }
   },
   {
    "box": {
     "id": "obj-exmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      100.0,
      40.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "ex 1 speed 0.05, ex 1 pressure 0.3, ex 1 pos 0.3, ex 2 pos 0.72, ex 2 speed 0.05, ex 2 pressure 0.5"
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-state",
     "maxclass": "message",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      520.0,
      20.0,
      400.0,
      22.0
     ],
     "outlettype": [
      ""
     ],
     "text": "pickup 1 pos 0.05 0.5, pickup 2 pos 0.3 0.5"
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "source": [
      "obj-bang",
      0
     ],
     "destination": [
      "obj-dec",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      1
     ],
     "destination": [
      "obj-modal",
      2
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      0
     ],
     "destination": [
      "obj-modal",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal",
      0
     ],
     "destination": [
      "obj-gain1",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal",
      1
     ],
     "destination": [
      "obj-gain2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-modal",
      2
     ],
     "destination": [
      "obj-gain3",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain1",
      0
     ],
     "destination": [
      "obj-dac",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain1",
      0
     ],
     "destination": [
      "obj-dac",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain2",
      0
     ],
     "destination": [
      "obj-dac",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain2",
      0
     ],
     "destination": [
      "obj-dac",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain3",
      0
     ],
     "destination": [
      "obj-dac",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-gain3",
      0
     ],
     "destination": [
      "obj-dac",
      1
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-b2-stop",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-s-speed2",
      0
     ],
     "destination": [
      "obj-m-speed2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-speed2",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-s-press2",
      0
     ],
     "destination": [
      "obj-m-press2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-press2",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-s-pos2",
      0
     ],
     "destination": [
      "obj-m-pos2",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-m-pos2",
      0
     ],
     "destination": [
      "obj-modal",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-exmigrate-state",
      0
     ],
     "source": [
      "obj-exmigrate-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-exmigrate-state",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-pickmigrate-state",
      0
     ],
     "source": [
      "obj-exmigrate-lb",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      0
     ],
     "source": [
      "obj-pickmigrate-state",
      0
     ]
    }
   }
  ]
 }
}