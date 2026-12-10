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
   1027.0,
   1066.0
  ],
  "bottomtoolbarpinned": 1,
  "description": "mlmat.modal Mass object test",
  "digest": "A moving mass loading a ringing string.",
  "boxes": [
   {
    "box": {
     "id": "obj-5",
     "maxclass": "toggle",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "int"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      76.0,
      287.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-3",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "patching_rect": [
      53.0,
      348.0,
      63.0,
      22.0
     ],
     "text": "metro 250"
    }
   },
   {
    "box": {
     "id": "obj-bang",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      40.0,
      60.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-dec",
     "linecount": 2,
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 3,
     "outlettype": [
      "jit_matrix",
      "jit_matrix",
      ""
     ],
     "patching_rect": [
      40.0,
      100.0,
      560.0,
      35.0
     ],
     "text": "mlmat.modal_decompose @structure string @length 0.65 @tension 300 @density 7850 @area 0.785 @count 24 @damping 0.15 @dampbeta 0.3"
    }
   },
   {
    "box": {
     "id": "obj-modal",
     "maxclass": "newobj",
     "numinlets": 3,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      "signal"
     ],
     "patching_rect": [
      40.0,
      160.0,
      560.0,
      22.0
     ],
     "text": "mlmat.modal~ 1 @mass 0.5 @masspos 0.3"
    }
   },
   {
    "box": {
     "id": "obj-gain",
     "maxclass": "gain~",
     "multichannelvariant": 0,
     "numinlets": 1,
     "numoutlets": 2,
     "outlettype": [
      "signal",
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      300.0,
      520.0,
      22.0,
      140.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-dac",
     "maxclass": "ezdac~",
     "numinlets": 2,
     "numoutlets": 0,
     "patching_rect": [
      420.0,
      620.0,
      45.0,
      45.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-p0",
     "maxclass": "button",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "bang"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      40.0,
      230.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-pluck0",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      21.0,
      184.0,
      150.0,
      22.0
     ],
     "text": "pluck 0.66 0.8"
    }
   },
   {
    "box": {
     "id": "obj-tgl",
     "maxclass": "toggle",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "int"
     ],
     "parameter_enable": 0,
     "patching_rect": [
      200.0,
      230.0,
      24.0,
      24.0
     ]
    }
   },
   {
    "box": {
     "id": "obj-lfo",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ],
     "patching_rect": [
      300.0,
      230.0,
      90.0,
      22.0
     ],
     "text": "cycle~ 0.15"
    }
   },
   {
    "box": {
     "id": "obj-gate",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "signal"
     ],
     "patching_rect": [
      300.0,
      265.0,
      60.0,
      22.0
     ],
     "text": "*~ 0."
    }
   },
   {
    "box": {
     "id": "obj-snap",
     "maxclass": "newobj",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "patching_rect": [
      300.0,
      300.0,
      90.0,
      22.0
     ],
     "text": "snapshot~ 50"
    }
   },
   {
    "box": {
     "id": "obj-scal",
     "maxclass": "newobj",
     "numinlets": 6,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      300.0,
      335.0,
      121.0,
      22.0
     ],
     "text": "scale -1. 1. 0.15 0.85"
    }
   },
   {
    "box": {
     "id": "obj-mpos",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      300.0,
      370.0,
      120.0,
      22.0
     ],
     "text": "masspos $1"
    }
   },
   {
    "box": {
     "id": "obj-l-lfo",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      200.0,
      212.0,
      300.0,
      20.0
     ],
     "text": "toggle: ride the mass along the string"
    }
   },
   {
    "box": {
     "id": "obj-lbl",
     "linecount": 3,
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      40.0,
      20.0,
      740.0,
      47.0
     ],
     "text": "The Mass object: half a gram loading the string at masspos -- the musical range for this wire, whose modal masses are about 2 g (heavier masses clamp the detune). Modes with an antinode there sag flat, node modes stay put -- inharmonic. The toggle rides the mass along the string (the moving-mass glissando) while it rings; the sliders set position and mass by hand. Compare @mass 0 for the unloaded string."
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-masspos",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      640.0,
      230.0,
      140.0,
      24.0
     ],
     "size": 1.0
    }
   },
   {
    "box": {
     "id": "obj-m-masspos",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      640.0,
      260.0,
      140.0,
      22.0
     ],
     "text": "masspos $1"
    }
   },
   {
    "box": {
     "id": "obj-l-mpos",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      640.0,
      210.0,
      140.0,
      20.0
     ],
     "text": "mass position"
    }
   },
   {
    "box": {
     "floatoutput": 1,
     "id": "obj-s-mass",
     "maxclass": "slider",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "parameter_enable": 0,
     "patching_rect": [
      640.0,
      330.0,
      140.0,
      24.0
     ],
     "size": 2.0
    }
   },
   {
    "box": {
     "id": "obj-m-mass",
     "maxclass": "message",
     "numinlets": 2,
     "numoutlets": 1,
     "outlettype": [
      ""
     ],
     "patching_rect": [
      640.0,
      360.0,
      140.0,
      22.0
     ],
     "text": "mass $1"
    }
   },
   {
    "box": {
     "id": "obj-l-mass",
     "maxclass": "comment",
     "numinlets": 1,
     "numoutlets": 0,
     "patching_rect": [
      640.0,
      310.0,
      140.0,
      20.0
     ],
     "text": "mass (g)"
    }
   },
   {
    "box": {
     "maxclass": "newobj",
     "id": "obj-route-pitch",
     "patching_rect": [
      640,
      100,
      90,
      22
     ],
     "text": "route pitch",
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      ""
     ]
    }
   },
   {
    "box": {
     "maxclass": "flonum",
     "id": "obj-pitch",
     "patching_rect": [
      640,
      130,
      80,
      22
     ],
     "numinlets": 1,
     "numoutlets": 1,
     "outlettype": [
      "float"
     ],
     "parameter_enable": 0
    }
   },
   {
    "box": {
     "maxclass": "comment",
     "id": "obj-l-pitch",
     "patching_rect": [
      640,
      82,
      140,
      15
     ],
     "text": "pitch (Hz): watch it sag under the mass",
     "numinlets": 1,
     "numoutlets": 0
    }
   },
   {
    "box": {
     "id": "obj-pickmigrate-lb",
     "maxclass": "newobj",
     "numinlets": 1,
     "numoutlets": 1,
     "patching_rect": [
      40.0,
      20.0,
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
     "text": "pickup 1 pos 0.05 0.5"
    }
   }
  ],
  "lines": [
   {
    "patchline": {
     "destination": [
      "obj-p0",
      0
     ],
     "source": [
      "obj-3",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-3",
      0
     ],
     "source": [
      "obj-5",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dec",
      0
     ],
     "source": [
      "obj-bang",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      2
     ],
     "source": [
      "obj-dec",
      1
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-modal",
      1
     ],
     "source": [
      "obj-dec",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dac",
      1
     ],
     "order": 0,
     "source": [
      "obj-gain",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-dac",
      0
     ],
     "order": 1,
     "source": [
      "obj-gain",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-snap",
      0
     ],
     "source": [
      "obj-gate",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gate",
      0
     ],
     "source": [
      "obj-lfo",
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
      "obj-m-mass",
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
      "obj-m-masspos",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gain",
      0
     ],
     "source": [
      "obj-modal",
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
      "obj-mpos",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-pluck0",
      0
     ],
     "source": [
      "obj-p0",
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
      "obj-pluck0",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-mass",
      0
     ],
     "source": [
      "obj-s-mass",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-m-masspos",
      0
     ],
     "source": [
      "obj-s-masspos",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-mpos",
      0
     ],
     "source": [
      "obj-scal",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-scal",
      0
     ],
     "source": [
      "obj-snap",
      0
     ]
    }
   },
   {
    "patchline": {
     "destination": [
      "obj-gate",
      1
     ],
     "source": [
      "obj-tgl",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-dec",
      2
     ],
     "destination": [
      "obj-route-pitch",
      0
     ]
    }
   },
   {
    "patchline": {
     "source": [
      "obj-route-pitch",
      0
     ],
     "destination": [
      "obj-pitch",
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
      "obj-pickmigrate-lb",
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
  ],
  "autosave": 0
 }
}